import Dispatch
import simd

/// Samples crisp, unoccluded, exposure-leveled colors from the highest-scoring front-facing camera view.
struct BestViewSampler: Sendable {
    private struct ViewData: Sendable {
        let depthSize: FrameSize
        let colorSize: FrameSize
        let cameraPosition: SIMD3<Float>
        let worldToCamera: simd_float4x4
        let depthIntrinsics: SIMD4<Float>
        let colorIntrinsics: SIMD4<Float>
        let rgb: [UInt8]
        /// Corrected metric depth at the input resolution (0 when invalid).
        let depth: [Float]
        /// Per-view multiplicative exposure gain fitted from overlapping views.
        var exposureGain: Float = 1

        init(_ view: DepthEstimate, keyframe: KeyframeImage? = nil) {
            let size = view.size
            self.depthSize = size
            self.cameraPosition = view.frame.position
            self.worldToCamera = view.image.worldToCamera
            self.depthIntrinsics = view.frame.intrinsics

            if let keyframe, keyframe.size.pixelCount > size.pixelCount,
               keyframe.size.width * size.height == size.width * keyframe.size.height, let hiRes = keyframe.decodeRGBA() {
                self.colorSize = keyframe.size
                self.rgb = hiRes
                self.colorIntrinsics = keyframe.size.croppingIntrinsics(
                    view.frame.intrinsics, from: SIMD2(Float(size.width), Float(size.height))
                )
            } else {
                self.colorSize = size
                self.rgb = view.depth.rgb
                self.colorIntrinsics = view.frame.intrinsics
            }

            let scale = view.correction.scale
            let shift = view.correction.shift
            let tilt = view.correction.tilt
            let half = Float(size.width) / 2
            let rawDepth = view.depth.depth
            let confidence = view.depth.confidence
            var metric = [Float](repeating: 0, count: size.pixelCount)
            for row in 0..<size.height {
                let offsetY = Float(row) / (Float(size.height) / 2) - 1
                let rowScale = scale + tilt.y * offsetY
                let rowBase = row * size.width
                for col in 0..<size.width {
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
            let x0 = min(max(Int(x), 0), max(colorSize.width - 2, 0))
            let y0 = min(max(Int(y), 0), max(colorSize.height - 2, 0))
            let u = min(max(x - Float(x0), 0), 1)
            let v = min(max(y - Float(y0), 0), 1)
            let i00 = (y0 * colorSize.width + x0) * 4
            let stepX = colorSize.width > 1 ? 4 : 0
            let stepY = colorSize.height > 1 ? colorSize.width * 4 : 0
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
            let xi = min(max(Int(x.rounded()), 0), colorSize.width - 1)
            let yi = min(max(Int(y.rounded()), 0), colorSize.height - 1)
            let off = (yi * colorSize.width + xi) * 4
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
            let step = max(viewI.depthSize.shortEdge / 12, 1)
            for j in (i + 1)..<min(i + 6, views.count) {
                let viewJ = views[j]
                var ratios: [Float] = []
                for row in stride(from: step, to: viewI.depthSize.height - step, by: step) {
                    for col in stride(from: step, to: viewI.depthSize.width - step, by: step) {
                        let p = row * viewI.depthSize.width + col
                        let d = viewI.depth[p]
                        guard d > 0 else { continue }
                        let world = estI.position(of: p, distance: d)
                        let camJ = viewJ.worldToCamera * SIMD4(world, 1)
                        guard camJ.z > 0.15 else { continue }
                        let fxJ = camJ.x / camJ.z * viewJ.depthIntrinsics.x + viewJ.depthIntrinsics.z
                        let fyJ = camJ.y / camJ.z * viewJ.depthIntrinsics.y + viewJ.depthIntrinsics.w
                        guard fxJ >= 2, fyJ >= 2, fxJ < Float(viewJ.depthSize.width - 2), fyJ < Float(viewJ.depthSize.height - 2) else { continue }
                        let pJ = Int(fyJ.rounded()) * viewJ.depthSize.width + Int(fxJ.rounded())
                        let dJ = viewJ.depth[pJ]
                        guard dJ > 0, abs(dJ - camJ.z) <= max(0.05, camJ.z * 0.08) else { continue }
                        let colorScaleI = Float(viewI.colorSize.width) / Float(viewI.depthSize.width)
                        let colorScaleJ = Float(viewJ.colorSize.width) / Float(viewJ.depthSize.width)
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
            let limit = Float(view.depthSize.width - 2)
            guard fxD >= 2, fyD >= 2, fxD < limit, fyD < Float(view.depthSize.height - 2) else { continue }

            let pixel = Int(fyD.rounded()) * view.depthSize.width + Int(fxD.rounded())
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
