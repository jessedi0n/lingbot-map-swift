import Dispatch
import simd

/// Samples crisp, unoccluded, exposure-leveled colors from the highest-scoring front-facing camera view.
struct BestViewSampler: Sendable {
    private struct ViewData: Sendable {
        let depthSide: Int
        let colorSide: Int
        let cameraPosition: SIMD3<Float>
        let worldToCamera: simd_float4x4
        let depthIntrinsics: SIMD4<Float>
        let colorIntrinsics: SIMD4<Float>
        let rgb: [UInt8]
        /// Corrected metric depth at `depthSide × depthSide` (0 when invalid).
        let depth: [Float]
        /// Per-view multiplicative exposure gain fitted from overlapping views.
        var exposureGain: Float = 1

        init(_ view: DepthEstimate, keyframe: KeyframeImage? = nil) {
            let side = view.side
            self.depthSide = side
            self.cameraPosition = view.frame.position
            self.worldToCamera = view.image.worldToCamera
            self.depthIntrinsics = view.frame.intrinsics

            if let keyframe, keyframe.side > side, let hiRes = keyframe.decodeRGBA() {
                self.colorSide = keyframe.side
                self.rgb = hiRes
                let ratio = Float(keyframe.side) / Float(side)
                self.colorIntrinsics = SIMD4(
                    view.frame.intrinsics.x * ratio,
                    view.frame.intrinsics.y * ratio,
                    (view.frame.intrinsics.z + 0.5) * ratio - 0.5,
                    (view.frame.intrinsics.w + 0.5) * ratio - 0.5
                )
            } else {
                self.colorSide = side
                self.rgb = view.depth.rgb
                self.colorIntrinsics = view.frame.intrinsics
            }

            let scale = view.correction.scale
            let shift = view.correction.shift
            let tilt = view.correction.tilt
            let half = Float(side) / 2
            let rawDepth = view.depth.depth
            let confidence = view.depth.confidence
            var metric = [Float](repeating: 0, count: side * side)
            for row in 0..<side {
                let offsetY = Float(row) / half - 1
                let rowScale = scale + tilt.y * offsetY
                let rowBase = row * side
                for col in 0..<side {
                    let p = rowBase + col
                    let conf = confidence[p]
                    guard conf.isFinite, conf >= 1.5 else { continue }
                    let d = rawDepth[p] * (rowScale + tilt.x * (Float(col) / half - 1)) + shift
                    if (0.15...12).contains(d) { metric[p] = d }
                }
            }
            self.depth = metric
        }

        @inline(__always)
        func sampleBilinear(x: Float, y: Float) -> SIMD3<UInt8> {
            let maxCoord = max(colorSide - 2, 0)
            let x0 = min(max(Int(x), 0), maxCoord)
            let y0 = min(max(Int(y), 0), maxCoord)
            let u = min(max(x - Float(x0), 0), 1)
            let v = min(max(y - Float(y0), 0), 1)
            let i00 = (y0 * colorSide + x0) * 4
            let stepX = colorSide > 1 ? 4 : 0
            let stepY = colorSide > 1 ? colorSide * 4 : 0
            let i10 = i00 + stepX
            let i01 = i00 + stepY
            let i11 = i01 + stepX
            let w00 = (1 - u) * (1 - v)
            let w10 = u * (1 - v)
            let w01 = (1 - u) * v
            let w11 = u * v
            let gain = exposureGain
            let r = (Float(rgb[i00]) * w00 + Float(rgb[i10]) * w10 + Float(rgb[i01]) * w01 + Float(rgb[i11]) * w11) * gain
            let g = (Float(rgb[i00 + 1]) * w00 + Float(rgb[i10 + 1]) * w10 + Float(rgb[i01 + 1]) * w01 + Float(rgb[i11 + 1]) * w11) * gain
            let b = (Float(rgb[i00 + 2]) * w00 + Float(rgb[i10 + 2]) * w10 + Float(rgb[i01 + 2]) * w01 + Float(rgb[i11 + 2]) * w11) * gain
            return SIMD3(UInt8(clamping: Int(r.rounded())), UInt8(clamping: Int(g.rounded())), UInt8(clamping: Int(b.rounded())))
        }

        @inline(__always)
        func lumaAt(x: Float, y: Float) -> Float {
            let xi = min(max(Int(x.rounded()), 0), colorSide - 1)
            let yi = min(max(Int(y.rounded()), 0), colorSide - 1)
            let off = (yi * colorSide + xi) * 4
            return 0.299 * Float(rgb[off]) + 0.587 * Float(rgb[off + 1]) + 0.114 * Float(rgb[off + 2])
        }
    }

    private let views: [ViewData]

    init(estimates: [DepthEstimate], keyframes: [KeyframeImage] = []) {
        let keyframeByID = Dictionary(uniqueKeysWithValues: keyframes.map { ($0.frameID, $0) })
        // Deduplicate by frame ID, keeping the latest estimate per view.
        var seen: Set<Int> = []
        var unique: [DepthEstimate] = []
        for estimate in estimates.reversed() where seen.insert(estimate.frame.id).inserted {
            unique.append(estimate)
        }
        unique.reverse()
        let ordered = unique
        var builtViews = ScanFusion.parallelMap(ordered) { est in
            ViewData(est, keyframe: keyframeByID[est.frame.id])
        }
        Self.equalizeExposure(&builtViews, estimates: ordered)
        self.views = builtViews
    }

    /// Fits a smooth per-view exposure gain from overlapping depth samples so auto-exposure
    /// changes between views don't produce bright/dark seams across texture charts.
    private static func equalizeExposure(_ views: inout [ViewData], estimates: [DepthEstimate]) {
        guard views.count >= 2 else { return }
        // Collect pairwise median log-luminance ratios between neighboring views.
        var edges: [(i: Int, j: Int, logRatio: Float)] = []
        for i in views.indices {
            let viewI = views[i]
            let estI = estimates[i]
            let step = max(viewI.depthSide / 12, 1)
            for j in (i + 1)..<min(i + 6, views.count) {
                let viewJ = views[j]
                var ratios: [Float] = []
                for row in stride(from: step, to: viewI.depthSide - step, by: step) {
                    for col in stride(from: step, to: viewI.depthSide - step, by: step) {
                        let p = row * viewI.depthSide + col
                        let d = viewI.depth[p]
                        guard d > 0 else { continue }
                        let world = estI.position(of: p, distance: d)
                        let camJ = viewJ.worldToCamera * SIMD4(world, 1)
                        guard camJ.z > 0.15 else { continue }
                        let fxJ = camJ.x / camJ.z * viewJ.depthIntrinsics.x + viewJ.depthIntrinsics.z
                        let fyJ = camJ.y / camJ.z * viewJ.depthIntrinsics.y + viewJ.depthIntrinsics.w
                        guard fxJ >= 2, fyJ >= 2, fxJ < Float(viewJ.depthSide - 2), fyJ < Float(viewJ.depthSide - 2) else { continue }
                        let pJ = Int(fyJ.rounded()) * viewJ.depthSide + Int(fxJ.rounded())
                        let dJ = viewJ.depth[pJ]
                        guard dJ > 0, abs(dJ - camJ.z) <= max(0.05, camJ.z * 0.08) else { continue }
                        let colorScaleI = Float(viewI.colorSide) / Float(viewI.depthSide)
                        let colorScaleJ = Float(viewJ.colorSide) / Float(viewJ.depthSide)
                        let lumaI = viewI.lumaAt(x: Float(col) * colorScaleI, y: Float(row) * colorScaleI)
                        let lumaJ = viewJ.lumaAt(x: fxJ * colorScaleJ, y: fyJ * colorScaleJ)
                        // Ignore clipped shadows and highlights.
                        guard (20...235).contains(lumaI), (20...235).contains(lumaJ) else { continue }
                        ratios.append(log(lumaJ / lumaI))
                    }
                }
                guard ratios.count >= 12 else { continue }
                ratios.sort()
                edges.append((i, j, ratios[ratios.count / 2]))
            }
        }
        guard !edges.isEmpty else { return }

        // Solve log(gain_i) - log(gain_j) ≈ log(luma_j / luma_i) with a light prior toward 0.
        var logGain = [Float](repeating: 0, count: views.count)
        for _ in 0..<8 {
            var sum = [Float](repeating: 0, count: views.count)
            var count = [Float](repeating: 0.5, count: views.count)
            for edge in edges {
                sum[edge.i] += logGain[edge.j] + edge.logRatio
                count[edge.i] += 1
                sum[edge.j] += logGain[edge.i] - edge.logRatio
                count[edge.j] += 1
            }
            var mean: Float = 0
            for i in logGain.indices {
                logGain[i] = sum[i] / count[i]
                mean += logGain[i]
            }
            mean /= Float(logGain.count)
            for i in logGain.indices { logGain[i] -= mean }
        }
        for i in views.indices {
            views[i].exposureGain = min(max(exp(logGain[i]), 0.75), 1.35)
        }
    }

    /// Returns the color from the sharpest front-facing, unoccluded view, or `nil` if none sees `position`.
    func sample(position: SIMD3<Float>, normal: SIMD3<Float>) -> SIMD3<UInt8>? {
        var bestScore: Float = 0
        var bestViewIndex = -1
        var bestX: Float = 0
        var bestY: Float = 0

        for index in views.indices {
            let view = views[index]
            let toCamera = view.cameraPosition - position
            let distSq = simd_length_squared(toCamera)
            guard distSq > 0.02 else { continue }
            let invDist = 1 / distSq.squareRoot()
            let facing = simd_dot(normal, toCamera * invDist)
            guard facing > 0.2 else { continue }

            // Quick upper-bound check before matrix multiply.
            let upperScore = facing / max(distSq, 0.04)
            guard upperScore > bestScore else { continue }

            let cam = view.worldToCamera * SIMD4(position, 1)
            guard cam.z > 0.15 else { continue }
            let invZ = 1 / cam.z
            let fxD = cam.x * invZ * view.depthIntrinsics.x + view.depthIntrinsics.z
            let fyD = cam.y * invZ * view.depthIntrinsics.y + view.depthIntrinsics.w
            let limit = Float(view.depthSide - 2)
            guard fxD >= 2, fyD >= 2, fxD < limit, fyD < limit else { continue }

            let pixel = Int(fyD.rounded()) * view.depthSide + Int(fxD.rounded())
            let measured = view.depth[pixel]
            guard measured > 0, abs(measured - cam.z) <= max(0.05, cam.z * 0.08) else { continue }

            bestScore = upperScore
            bestViewIndex = index
            bestX = cam.x * invZ * view.colorIntrinsics.x + view.colorIntrinsics.z
            bestY = cam.y * invZ * view.colorIntrinsics.y + view.colorIntrinsics.w
        }
        guard bestViewIndex >= 0 else { return nil }
        return views[bestViewIndex].sampleBilinear(x: bestX, y: bestY)
    }

    /// Replaces vertex colors on `mesh` with crisp best-view colors where visible.
    func colorVertices(of mesh: inout Mesh) {
        guard !views.isEmpty, mesh.positions.count == mesh.normals.count, mesh.positions.count == mesh.colors.count else { return }
        let count = mesh.positions.count
        let positions = mesh.positions
        let normals = mesh.normals
        var updated = mesh.colors
        updated.withUnsafeMutableBufferPointer { buf in
            nonisolated(unsafe) let dst = buf
            DispatchQueue.concurrentPerform(iterations: count) { i in
                if let color = self.sample(position: positions[i], normal: normals[i]) {
                    dst[i] = color
                }
            }
        }
        mesh.colors = updated
    }
}
