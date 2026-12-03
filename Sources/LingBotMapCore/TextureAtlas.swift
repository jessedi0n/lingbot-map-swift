import Dispatch
import Foundation
import simd

/// A triangle mesh paired with a packed RGBA texture atlas, optional tangent-space normal map, and per-corner UVs.
public struct TexturedMesh: Identifiable, Sendable {
    public let id = UUID()
    public let mesh: Mesh
    /// One UV coordinate per triangle corner (`mesh.indices.count` entries, V up for OBJ/USDZ).
    public let uvs: [SIMD2<Float>]
    public let textureWidth: Int
    public let textureHeight: Int
    /// Tightly packed RGBA8 sRGB color atlas (`textureWidth * textureHeight * 4` bytes, top-to-bottom).
    public let textureRGBA: [UInt8]
    /// Optional tightly packed RGBA8 tangent-space normal map baked from the unsimplified TSDF mesh
    /// (`textureWidth * textureHeight * 4` bytes, OpenGL/USDZ convention: +X right, +Y up, +Z out).
    public let normalRGBA: [UInt8]?

    public init(
        mesh: Mesh,
        uvs: [SIMD2<Float>],
        textureWidth: Int,
        textureHeight: Int,
        textureRGBA: [UInt8],
        normalRGBA: [UInt8]? = nil
    ) {
        self.mesh = mesh
        self.uvs = uvs
        self.textureWidth = textureWidth
        self.textureHeight = textureHeight
        self.textureRGBA = textureRGBA
        self.normalRGBA = normalRGBA
    }
}

/// Spatial hash over the unsimplified TSDF mesh's vertices so normal-map baking can query fine surface
/// normals in O(1) per atlas texel without back-wall leakage.
struct DenseNormalSampler: Sendable {
    private struct Cell: Hashable {
        let x: Int32
        let y: Int32
        let z: Int32
    }

    private let positions: [SIMD3<Float>]
    private let normals: [SIMD3<Float>]
    private let cellSize: Float
    private let maxDistanceSq: Float
    private let buckets: [Cell: [Int32]]

    init?(mesh: Mesh, cellSize: Float = 0.03) {
        guard !mesh.positions.isEmpty, mesh.positions.count == mesh.normals.count, cellSize > 0 else { return nil }
        self.positions = mesh.positions
        self.normals = mesh.normals
        self.cellSize = cellSize
        // Stay within cellSize so the ±1 cell neighborhood never misses an in-range vertex.
        self.maxDistanceSq = cellSize * cellSize

        let invCell = 1 / cellSize
        var map: [Cell: [Int32]] = [:]
        map.reserveCapacity(mesh.positions.count / 4)
        for index in mesh.positions.indices {
            let p = mesh.positions[index] * invCell
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite,
                  abs(p.x) < 100_000, abs(p.y) < 100_000, abs(p.z) < 100_000 else { continue }
            let cell = Cell(x: Int32(floor(p.x)), y: Int32(floor(p.y)), z: Int32(floor(p.z)))
            map[cell, default: []].append(Int32(index))
        }
        self.buckets = map
    }

    /// Inverse-distance-weighted dense normal near `position` that agrees with `surfaceNormal`, or `nil`
    /// if no compatible dense vertex lies within the search radius.
    @inline(__always)
    func sample(near position: SIMD3<Float>, surfaceNormal: SIMD3<Float>) -> SIMD3<Float>? {
        let scaled = position / cellSize
        guard scaled.x.isFinite, scaled.y.isFinite, scaled.z.isFinite,
              abs(scaled.x) < 100_000, abs(scaled.y) < 100_000, abs(scaled.z) < 100_000 else { return nil }
        let cx = Int32(floor(scaled.x))
        let cy = Int32(floor(scaled.y))
        let cz = Int32(floor(scaled.z))

        var weighted = SIMD3<Float>.zero
        var totalWeight: Float = 0
        for dz: Int32 in -1...1 {
            for dy: Int32 in -1...1 {
                for dx: Int32 in -1...1 {
                    guard let indices = buckets[Cell(x: cx &+ dx, y: cy &+ dy, z: cz &+ dz)] else { continue }
                    for raw in indices {
                        let i = Int(raw)
                        let distSq = simd_length_squared(positions[i] - position)
                        guard distSq <= maxDistanceSq else { continue }
                        let n = normals[i]
                        // Reject opposing faces on thin walls or nearby corners.
                        guard simd_dot(n, surfaceNormal) > 0.35 else { continue }
                        let w = 1 / (distSq + 1e-5)
                        weighted += n * w
                        totalWeight += w
                    }
                }
            }
        }
        guard totalWeight > 0 else { return nil }
        let len = simd_length(weighted)
        return len > 1e-5 ? weighted / len : nil
    }
}

enum TextureAtlasBuilder {
    private struct ChartKey: Hashable {
        let bx: Int32
        let by: Int32
        let bz: Int32
        /// 0..5 for +X, -X, +Y, -Y, +Z, -Z.
        let axis: Int8
    }

    private struct Chart {
        let axis: Int8
        let triangles: [Int]
        let minUV: SIMD2<Float>
        let maxUV: SIMD2<Float>
    }

    private struct PlacedChart {
        let chart: Chart
        let originX: Int
        let originY: Int
        let width: Int
        let height: Int
    }

    /// Gutter width in texels bled around every chart; at most the chart padding.
    static let gutterPasses = 4

    static func build(
        mesh: Mesh,
        denseMesh: Mesh? = nil,
        sampler: BestViewSampler,
        atlasSize: Int = 2048,
        chartMeters: Float = 0.24
    ) throws -> TexturedMesh {
        let triCount = mesh.triangleCount
        guard triCount > 0, mesh.positions.count == mesh.normals.count, mesh.positions.count == mesh.colors.count else {
            throw ReconstructionError.invalidGeometry
        }

        // 1. Group triangles into axis-aligned planar charts by quantized block + dominant normal direction.
        var grouped: [ChartKey: [Int]] = [:]
        grouped.reserveCapacity(max(triCount / 32, 16))
        for t in 0..<triCount {
            let p0 = mesh.positions[Int(mesh.indices[t * 3])]
            let p1 = mesh.positions[Int(mesh.indices[t * 3 + 1])]
            let p2 = mesh.positions[Int(mesh.indices[t * 3 + 2])]
            let centroid = (p0 + p1 + p2) / 3
            let scaled = centroid / chartMeters
            guard scaled.x.isFinite, scaled.y.isFinite, scaled.z.isFinite,
                  abs(scaled.x) < 100_000, abs(scaled.y) < 100_000, abs(scaled.z) < 100_000 else { continue }
            let faceNormal = simd_cross(p1 - p0, p2 - p0)
            let absN = simd_abs(faceNormal)
            let axis: Int8
            if absN.x >= absN.y, absN.x >= absN.z {
                axis = faceNormal.x >= 0 ? 0 : 1
            } else if absN.y >= absN.x, absN.y >= absN.z {
                axis = faceNormal.y >= 0 ? 2 : 3
            } else {
                axis = faceNormal.z >= 0 ? 4 : 5
            }
            let block = SIMD3<Int32>(floor(scaled))
            grouped[ChartKey(bx: block.x, by: block.y, bz: block.z, axis: axis), default: []].append(t)
        }

        // 2. Compute 2D projected bounding boxes per chart.
        var charts: [Chart] = []
        charts.reserveCapacity(grouped.count)
        // Key order, kept for equal heights by the stable sort below, makes the atlas the same on every run.
        let ordered = grouped.sorted { a, b in
            (a.key.bz, a.key.by, a.key.bx, a.key.axis) < (b.key.bz, b.key.by, b.key.bx, b.key.axis)
        }
        for (key, triangles) in ordered {
            var lo = SIMD2<Float>(repeating: .infinity)
            var hi = SIMD2<Float>(repeating: -.infinity)
            for t in triangles {
                for corner in 0..<3 {
                    let uv = project(mesh.positions[Int(mesh.indices[t * 3 + corner])], axis: key.axis)
                    lo = simd_min(lo, uv)
                    hi = simd_max(hi, uv)
                }
            }
            charts.append(Chart(axis: key.axis, triangles: triangles, minUV: lo, maxUV: hi))
        }

        // Sort tallest-first for clean shelf packing.
        charts.sort { ($0.maxUV.y - $0.minUV.y) > ($1.maxUV.y - $1.minUV.y) }

        // 3. Binary search for the highest texels-per-meter scale that packs all charts into atlasSize × atlasSize.
        // Gap between charts and around the atlas edge, filled by the gutter dilation below so bilinear
        // filtering and the first mip levels never pick up a neighboring chart or empty texels.
        let padding = 4
        func pack(scale: Float) -> [PlacedChart]? {
            var placed: [PlacedChart] = []
            placed.reserveCapacity(charts.count)
            var x = padding
            var y = padding
            var shelfHeight = 0
            for chart in charts {
                let w = max(2, Int(ceil((chart.maxUV.x - chart.minUV.x) * scale)))
                let h = max(2, Int(ceil((chart.maxUV.y - chart.minUV.y) * scale)))
                if w + padding * 2 > atlasSize || h + padding * 2 > atlasSize { return nil }
                if x + w + padding > atlasSize {
                    x = padding
                    y += shelfHeight + padding
                    shelfHeight = 0
                }
                if y + h + padding > atlasSize { return nil }
                placed.append(PlacedChart(chart: chart, originX: x, originY: y, width: w, height: h))
                x += w + padding
                shelfHeight = max(shelfHeight, h)
            }
            return placed
        }

        var lowScale: Float = 1
        var highScale: Float = 1024
        var bestPlaced: [PlacedChart] = []
        var bestScale: Float = lowScale
        // Find an upper bound that fails or caps at 1024 px/m.
        if let top = pack(scale: highScale) {
            bestPlaced = top
            bestScale = highScale
        } else {
            for _ in 0..<14 {
                let mid = (lowScale + highScale) * 0.5
                if let attempt = pack(scale: mid) {
                    bestPlaced = attempt
                    bestScale = mid
                    lowScale = mid
                } else {
                    highScale = mid
                }
            }
        }
        guard !bestPlaced.isEmpty else { throw ReconstructionError.invalidGeometry }

        // 4. Compute per-corner UVs and rasterize each chart in parallel.
        var uvs = [SIMD2<Float>](repeating: .zero, count: mesh.indices.count)
        let invAtlas = 1 / Float(atlasSize)
        for item in bestPlaced {
            let chart = item.chart
            let ox = Float(item.originX)
            let oy = Float(item.originY)
            for t in chart.triangles {
                for corner in 0..<3 {
                    let idx = t * 3 + corner
                    let local = (project(mesh.positions[Int(mesh.indices[idx])], axis: chart.axis) - chart.minUV) * bestScale
                    let px = ox + min(max(local.x, 0.5), Float(item.width) - 0.5)
                    let py = oy + min(max(local.y, 0.5), Float(item.height) - 0.5)
                    // OBJ V=0 is bottom, PNG row 0 is top.
                    uvs[idx] = SIMD2(px * invAtlas, 1 - py * invAtlas)
                }
            }
        }

        // Only bake a tangent-space normal map when a higher-density reference mesh was provided.
        let normalSampler: DenseNormalSampler? = denseMesh.flatMap { dense in
            dense.triangleCount > mesh.triangleCount ? DenseNormalSampler(mesh: dense) : nil
        }

        var rgba = [UInt8](repeating: 0, count: atlasSize * atlasSize * 4)
        var normalRGBA: [UInt8] = normalSampler != nil
            ? Self.neutralNormalBuffer(count: atlasSize * atlasSize)
            : []
        var filled = [UInt8](repeating: 0, count: atlasSize * atlasSize)
        let placedList = bestPlaced
        let scale = bestScale
        let bakedUVs = uvs
        rgba.withUnsafeMutableBufferPointer { rgbaBuf in
            normalRGBA.withUnsafeMutableBufferPointer { normalBuf in
                filled.withUnsafeMutableBufferPointer { filledBuf in
                    nonisolated(unsafe) let dstRGBA = rgbaBuf
                    nonisolated(unsafe) let dstNormal = normalBuf
                    nonisolated(unsafe) let dstFilled = filledBuf
                    let bakeNormals = normalSampler != nil
                    DispatchQueue.concurrentPerform(iterations: placedList.count) { chartIndex in
                        let item = placedList[chartIndex]
                        let chart = item.chart
                        let ox = Float(item.originX)
                        let oy = Float(item.originY)
                        for t in chart.triangles {
                            let c0Idx = t * 3
                            let i0 = Int(mesh.indices[c0Idx])
                            let i1 = Int(mesh.indices[c0Idx + 1])
                            let i2 = Int(mesh.indices[c0Idx + 2])
                            let p0 = mesh.positions[i0], p1 = mesh.positions[i1], p2 = mesh.positions[i2]
                            let n0 = mesh.normals[i0], n1 = mesh.normals[i1], n2 = mesh.normals[i2]
                            let c0 = mesh.colors[i0], c1 = mesh.colors[i1], c2 = mesh.colors[i2]

                            let v0 = (project(p0, axis: chart.axis) - chart.minUV) * scale + SIMD2(ox, oy)
                            let v1 = (project(p1, axis: chart.axis) - chart.minUV) * scale + SIMD2(ox, oy)
                            let v2 = (project(p2, axis: chart.axis) - chart.minUV) * scale + SIMD2(ox, oy)

                            let minX = max(item.originX, Int(floor(min(v0.x, min(v1.x, v2.x)))))
                            let maxX = min(item.originX + item.width - 1, Int(ceil(max(v0.x, max(v1.x, v2.x)))))
                            let minY = max(item.originY, Int(floor(min(v0.y, min(v1.y, v2.y)))))
                            let maxY = min(item.originY + item.height - 1, Int(ceil(max(v0.y, max(v1.y, v2.y)))))
                            guard minX <= maxX, minY <= maxY else { continue }

                            let denom = (v1.y - v2.y) * (v0.x - v2.x) + (v2.x - v1.x) * (v0.y - v2.y)
                            guard abs(denom) > 1e-6 else { continue }
                            let invDenom = 1 / denom

                            // Unnormalized triangle tangent & bitangent matching USDZ/OpenGL `primvars:st` (+u right, +v up).
                            var triT = SIMD3<Float>.zero
                            var triB = SIMD3<Float>.zero
                            var hasTangentFrame = false
                            if bakeNormals {
                                let uv0 = bakedUVs[c0Idx], uv1 = bakedUVs[c0Idx + 1], uv2 = bakedUVs[c0Idx + 2]
                                let e1 = p1 - p0, e2 = p2 - p0
                                let du1 = uv1.x - uv0.x, dv1 = uv1.y - uv0.y
                                let du2 = uv2.x - uv0.x, dv2 = uv2.y - uv0.y
                                let uvDet = du1 * dv2 - du2 * dv1
                                if abs(uvDet) > 1e-12 {
                                    let invUV = 1 / uvDet
                                    triT = (e1 * dv2 - e2 * dv1) * invUV
                                    triB = (e2 * du1 - e1 * du2) * invUV
                                    hasTangentFrame = simd_length_squared(triT) > 1e-10
                                }
                            }

                            for py in minY...maxY {
                                let sy = Float(py) + 0.5
                                for px in minX...maxX {
                                    let sx = Float(px) + 0.5
                                    let w0 = ((v1.y - v2.y) * (sx - v2.x) + (v2.x - v1.x) * (sy - v2.y)) * invDenom
                                    let w1 = ((v2.y - v0.y) * (sx - v2.x) + (v0.x - v2.x) * (sy - v2.y)) * invDenom
                                    let w2 = 1 - w0 - w1
                                    // Small epsilon covers triangle edges cleanly.
                                    guard w0 >= -0.05, w1 >= -0.05, w2 >= -0.05 else { continue }
                                    let pos = p0 * w0 + p1 * w1 + p2 * w2
                                    let rawNormal = n0 * w0 + n1 * w1 + n2 * w2
                                    let normLen = simd_length(rawNormal)
                                    let normal = normLen > 1e-5 ? rawNormal / normLen : n0
                                    let color: SIMD3<UInt8>
                                    if let sampled = sampler.sample(position: pos, normal: normal) {
                                        color = sampled
                                    } else {
                                        let r = Float(c0.x) * w0 + Float(c1.x) * w1 + Float(c2.x) * w2
                                        let g = Float(c0.y) * w0 + Float(c1.y) * w1 + Float(c2.y) * w2
                                        let b = Float(c0.z) * w0 + Float(c1.z) * w1 + Float(c2.z) * w2
                                        color = SIMD3(UInt8(clamping: Int(r.rounded())), UInt8(clamping: Int(g.rounded())), UInt8(clamping: Int(b.rounded())))
                                    }
                                    let pixelIndex = py * atlasSize + px
                                    let offset = pixelIndex * 4
                                    dstRGBA[offset] = color.x
                                    dstRGBA[offset + 1] = color.y
                                    dstRGBA[offset + 2] = color.z
                                    dstRGBA[offset + 3] = 255
                                    dstFilled[pixelIndex] = 1

                                    if let normalSampler, hasTangentFrame,
                                       let denseNormal = normalSampler.sample(near: pos, surfaceNormal: normal) {
                                        let encoded = Self.encodeTangentNormal(denseNormal, normal: normal, rawT: triT, rawB: triB)
                                        dstNormal[offset] = encoded.x
                                        dstNormal[offset + 1] = encoded.y
                                        dstNormal[offset + 2] = encoded.z
                                        dstNormal[offset + 3] = 255
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Four-pixel gutter dilation so bilinear filtering and mipmaps never bleed seams.
        if normalSampler != nil {
            var normalFilled = filled
            dilate(&rgba, filled: &filled, size: atlasSize, passes: gutterPasses)
            dilate(&normalRGBA, filled: &normalFilled, size: atlasSize, passes: gutterPasses)
        } else {
            dilate(&rgba, filled: &filled, size: atlasSize, passes: gutterPasses)
        }

        return TexturedMesh(
            mesh: mesh,
            uvs: uvs,
            textureWidth: atlasSize,
            textureHeight: atlasSize,
            textureRGBA: rgba,
            normalRGBA: normalSampler != nil ? normalRGBA : nil
        )
    }

    private static func neutralNormalBuffer(count: Int) -> [UInt8] {
        var bytes = [UInt8](repeating: 255, count: count * 4)
        for i in 0..<count {
            bytes[i * 4] = 128
            bytes[i * 4 + 1] = 128
        }
        return bytes
    }

    /// Projects `denseNormal` into the orthogonalized tangent frame `(T, B, N)` and encodes to 8-bit RGB.
    /// Scene-space -> Y-up is a proper 180° X rotation (`det = +1`), so tangent-space coordinates are invariant.
    @inline(__always)
    static func encodeTangentNormal(
        _ denseNormal: SIMD3<Float>, normal: SIMD3<Float>, rawT: SIMD3<Float>, rawB: SIMD3<Float>
    ) -> SIMD3<UInt8> {
        let orthoT = rawT - normal * simd_dot(normal, rawT)
        let tLen = simd_length(orthoT)
        guard tLen > 1e-5 else { return SIMD3(128, 128, 255) }
        let T = orthoT / tLen
        let crossNT = simd_cross(normal, T)
        let B = simd_dot(crossNT, rawB) < 0 ? -crossNT : crossNT
        var ts = SIMD3<Float>(
            simd_dot(denseNormal, T),
            simd_dot(denseNormal, B),
            max(simd_dot(denseNormal, normal), 0.1)
        )
        let len = simd_length(ts)
        if len > 1e-5 { ts /= len } else { ts = SIMD3(0, 0, 1) }
        return SIMD3(
            UInt8(clamping: Int(((ts.x * 0.5 + 0.5) * 255).rounded())),
            UInt8(clamping: Int(((ts.y * 0.5 + 0.5) * 255).rounded())),
            UInt8(clamping: Int(((ts.z * 0.5 + 0.5) * 255).rounded()))
        )
    }

    @inline(__always)
    private static func project(_ p: SIMD3<Float>, axis: Int8) -> SIMD2<Float> {
        switch axis {
        case 0, 1: SIMD2(p.z, p.y)
        case 2, 3: SIMD2(p.x, p.z)
        default:   SIMD2(p.x, p.y)
        }
    }

    /// Morphological edge dilation: each pass, every unfilled texel with a filled 8-connected neighbor
    /// takes the average color of those neighbors and counts as filled for the next pass.
    static func dilate(_ rgba: inout [UInt8], filled: inout [UInt8], size: Int, passes: Int) {
        guard size > 0, passes > 0, filled.count == size * size, rgba.count == size * size * 4 else { return }
        var next = filled
        for _ in 0..<passes {
            next = filled
            rgba.withUnsafeMutableBufferPointer { rgbaBuf in
                filled.withUnsafeBufferPointer { filledBuf in
                    next.withUnsafeMutableBufferPointer { nextBuf in
                        // Each pass only reads filled texels and only writes unfilled ones, so rows run in parallel.
                        nonisolated(unsafe) let color = rgbaBuf
                        nonisolated(unsafe) let mask = filledBuf
                        nonisolated(unsafe) let grown = nextBuf
                        DispatchQueue.concurrentPerform(iterations: size) { y in
                            let y0 = max(y - 1, 0), y1 = min(y + 1, size - 1)
                            for x in 0..<size where mask[y * size + x] == 0 {
                                let x0 = max(x - 1, 0), x1 = min(x + 1, size - 1)
                                var r = 0, g = 0, b = 0, count = 0
                                for ny in y0...y1 {
                                    for nx in x0...x1 {
                                        let n = ny * size + nx
                                        guard mask[n] != 0 else { continue }
                                        r += Int(color[n * 4])
                                        g += Int(color[n * 4 + 1])
                                        b += Int(color[n * 4 + 2])
                                        count += 1
                                    }
                                }
                                guard count > 0 else { continue }
                                let idx = y * size + x
                                color[idx * 4] = UInt8((r + count / 2) / count)
                                color[idx * 4 + 1] = UInt8((g + count / 2) / count)
                                color[idx * 4 + 2] = UInt8((b + count / 2) / count)
                                color[idx * 4 + 3] = 255
                                grown[idx] = 1
                            }
                        }
                    }
                }
            }
            swap(&filled, &next)
        }
    }
}

extension ScanFusion {
    /// Builds a textured triangle mesh with an axis-aligned best-view texture atlas. Call after `refine()`.
    /// Pass `keyframes` (for example 1024 px HEIC frames) to bake higher-resolution textures than the model inputs.
    ///
    /// The mesh is first simplified with `Mesh.simplified(maxError: simplifyError)` (2 mm by default), so flat
    /// surfaces bake into fewer, larger triangles and the export shrinks; fine geometric shading from the
    /// unsimplified mesh is preserved in a tangent-space normal map. Pass `0` to keep the full TSDF mesh.
    public func texturedMesh(
        voxelSize: Float? = nil, atlasSize: Int = 2048, keyframes: [KeyframeImage] = [], simplifyError: Float = 0.002
    ) throws -> TexturedMesh {
        let filteredDepths = views.count >= 3 ? try consensusFilteredDepths() : nil
        let sampler = BestViewSampler(estimates: views, keyframes: keyframes)
        let denseMesh = try mesh(voxelSize: voxelSize, backend: .automatic, filteredDepths: filteredDepths, sampler: sampler)
        let atlasMesh = denseMesh.simplified(maxError: simplifyError)
        return try TextureAtlasBuilder.build(mesh: atlasMesh, denseMesh: denseMesh, sampler: sampler, atlasSize: atlasSize)
    }

    /// Builds the full-density vertex-colored TSDF mesh (for high-detail PLY export), the QEM-simplified
    /// textured mesh with baked tangent-space normal map (for USDZ/OBJ and Metal), and the 3D Gaussian splats
    /// in one pass, decoding `keyframes` and computing consensus-filtered depths only once. Call after `refine()`.
    public func finalSurfaces(
        voxelSize: Float? = nil, atlasSize: Int = 2048, splatVoxelSize: Float = 0.015,
        keyframes: [KeyframeImage] = [], backend: TSDFBackend = .automatic, simplifyError: Float = 0.002
    ) throws -> (mesh: Mesh, textured: TexturedMesh, splats: GaussianSplatCloud) {
        let filteredDepths = views.count >= 3 ? try consensusFilteredDepths() : nil
        let sampler = BestViewSampler(estimates: views, keyframes: keyframes)
        let denseMesh = try mesh(voxelSize: voxelSize, backend: backend, filteredDepths: filteredDepths, sampler: sampler)
        let atlasMesh = denseMesh.simplified(maxError: simplifyError)
        let textured = try TextureAtlasBuilder.build(mesh: atlasMesh, denseMesh: denseMesh, sampler: sampler, atlasSize: atlasSize)
        let splats = try gaussianSplats(voxelSize: splatVoxelSize, filteredDepths: filteredDepths, sampler: sampler)
        return (denseMesh, textured, splats)
    }
}
