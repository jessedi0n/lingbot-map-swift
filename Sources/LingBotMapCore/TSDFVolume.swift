import Foundation
import simd

/// A colored triangle mesh in scene coordinates.
public struct Mesh: Identifiable, Sendable {
    public let id = UUID()
    public var positions: [SIMD3<Float>] = []
    public var normals: [SIMD3<Float>] = []
    public var colors: [SIMD3<UInt8>] = []
    /// Three vertex indices per triangle.
    public var indices: [UInt32] = []

    public init() {}

    public var triangleCount: Int { indices.count / 3 }
}

/// Truncated signed distance fusion in sparse 8³ voxel blocks.
///
/// Each depth map updates the signed distance to the nearest surface along its
/// rays, so surfaces seen many times average out and empty space seen through
/// removes stray depth. `mesh()` extracts the zero crossing with surface nets.
struct TSDFVolume {
    static let blockSide = 8
    static let blockVolume = blockSide * blockSide * blockSide
    /// Upper bound of the accumulated distance and color weights.
    static let maxWeight: Float = 64

    struct Voxel {
        /// Signed distance in units of the truncation distance, positive in front of the surface.
        var distance: Float = 1
        var weight: Float = 0
        var color = SIMD3<Float>.zero
        var colorWeight: Float = 0
    }

    let voxelSize: Float
    let truncation: Float
    private(set) var blocks: [SIMD3<Int32>: [Voxel]] = [:]

    init(voxelSize: Float, truncationVoxels: Float = 4) {
        self.voxelSize = voxelSize
        self.truncation = voxelSize * truncationVoxels
    }

    /// A volume with already-fused blocks, for example read back from `MetalTSDFVolume`.
    init(voxelSize: Float, truncationVoxels: Float = 4, blocks: [SIMD3<Int32>: [Voxel]]) {
        self.init(voxelSize: voxelSize, truncationVoxels: truncationVoxels)
        self.blocks = blocks
    }

    /// Integrates one corrected depth estimate. `step` samples every n-th pixel when allocating blocks.
    /// Pass `precomputedDepth` to reuse an already-filtered metric depth map (0 where invalid).
    /// Optional grazing weights multiply the standard confidence/depth integration weight.
    mutating func integrate(
        _ view: DepthEstimate, step: Int = 2, precomputedDepth: [Float]? = nil, grazingWeights: [Float]? = nil
    ) {
        let size = view.size
        let width = size.width, height = size.height
        let confidence = view.depth.confidence
        let depth: [Float]
        if let precomputedDepth, precomputedDepth.count == size.pixelCount {
            depth = precomputedDepth
        } else {
            depth = Self.filteredDepth(of: view)
        }

        let voxelSize = self.voxelSize
        let truncation = self.truncation
        let blockSize = voxelSize * Float(Self.blockSide)
        let intrinsics = view.frame.intrinsics
        let touched = Self.touchedBlocks(of: view, depth: depth, step: step, voxelSize: voxelSize, truncation: truncation)

        let worldToCamera = view.image.worldToCamera
        let lastX = Float(width - 1), lastY = Float(height - 1)
        let rgb = view.depth.rgb
        // Moving one voxel along each block axis moves the camera-space point by a fixed amount.
        let stepX = (worldToCamera * SIMD4(voxelSize, 0, 0, 0))
        let stepY = (worldToCamera * SIMD4(0, voxelSize, 0, 0))
        let stepZ = (worldToCamera * SIMD4(0, 0, voxelSize, 0))
        func update(
            _ voxels: UnsafeMutableBufferPointer<Voxel>, key: SIMD3<Int32>,
            depth: UnsafeBufferPointer<Float>, confidence: UnsafeBufferPointer<Float>, rgb: UnsafeBufferPointer<UInt8>
        ) -> Bool {
            let origin = SIMD3<Float>(key) * blockSize + voxelSize / 2
            let base = worldToCamera * SIMD4(origin, 1)
            var changed = false
            var index = 0
            let invTruncation = 1 / truncation
            for z in 0..<Self.blockSide {
                let zBase = base + Float(z) * stepZ
                for y in 0..<Self.blockSide {
                    var camera = zBase + Float(y) * stepY
                    for _ in 0..<Self.blockSide {
                        defer {
                            camera += stepX
                            index += 1
                        }
                        guard camera.z > 0.1 else { continue }
                        let invZ = 1 / camera.z
                        let x = (camera.x * invZ * intrinsics.x + intrinsics.z).rounded()
                        let y = (camera.y * invZ * intrinsics.y + intrinsics.w).rounded()
                        guard x >= 1, y >= 1, x < lastX, y < lastY else { continue }
                        let pixel = Int(y) * width + Int(x)
                        let measured = depth[pixel]
                        guard measured > 0 else { continue }
                        let signed = measured - camera.z
                        guard signed > -truncation else { continue }
                        let value = min(1, signed * invTruncation)
                        // Farther and less confident depth counts less.
                        let baseWeight = min(confidence[pixel], 8) / max(measured, 0.5)
                        let weight = grazingWeights.map { baseWeight * $0[pixel] } ?? baseWeight
                        let oldWeight = voxels[index].weight
                        let total = oldWeight + weight
                        voxels[index].distance = (voxels[index].distance * oldWeight + value * weight) / total
                        voxels[index].weight = min(total, Self.maxWeight)
                        // Only color voxels inside the surface truncation band, weighted by proximity
                        // to the surface and closer pixel footprint so empty-space rays don't smear colors.
                        if signed < truncation {
                            let proximity = max(0.1, 1 - abs(signed) * invTruncation)
                            let cw = weight * proximity / max(measured, 0.5)
                            let oldColorWeight = voxels[index].colorWeight
                            let totalColor = oldColorWeight + cw
                            let rgbBase = pixel * 4
                            let color = SIMD3(Float(rgb[rgbBase]), Float(rgb[rgbBase + 1]), Float(rgb[rgbBase + 2]))
                            voxels[index].color = (voxels[index].color * oldColorWeight + color * cw) / totalColor
                            voxels[index].colorWeight = min(totalColor, Self.maxWeight)
                        }
                        changed = true
                    }
                }
            }
            return changed
        }
        depth.withUnsafeBufferPointer { depth in
            confidence.withUnsafeBufferPointer { confidence in
                rgb.withUnsafeBufferPointer { rgb in
                    for key in touched {
                        if blocks[key] != nil {
                            _ = blocks[key]!.withUnsafeMutableBufferPointer {
                                update($0, key: key, depth: depth, confidence: confidence, rgb: rgb)
                            }
                        } else {
                            var voxels = [Voxel](repeating: Voxel(), count: Self.blockVolume)
                            if voxels.withUnsafeMutableBufferPointer({
                                update($0, key: key, depth: depth, confidence: confidence, rgb: rgb)
                            }) {
                                blocks[key] = voxels
                            }
                        }
                    }
                }
            }
        }
    }

    /// Corrected metric depth once per pixel, with zero where it is unreliable or on a depth edge.
    static func filteredDepth(of view: DepthEstimate) -> [Float] {
        let size = view.size
        let width = size.width, height = size.height
        let count = size.pixelCount
        let confidence = view.depth.confidence
        let scale = view.correction.scale
        let shift = view.correction.shift
        let tilt = view.correction.tilt
        let half = Float(width) / 2
        let rawDepth = view.depth.depth
        let limit = 1 + 0.12 * Float(ModelInput.previewSide) / Float(size.shortEdge)

        var corrected = [Float](repeating: 0, count: count)
        for row in 0..<height {
            let offsetY = Float(row) / (Float(height) / 2) - 1
            let rowScale = scale + tilt.y * offsetY
            let rowBase = row * width
            for column in 0..<width {
                let pixel = rowBase + column
                let offsetX = Float(column) / half - 1
                corrected[pixel] = rawDepth[pixel] * (rowScale + tilt.x * offsetX) + shift
            }
        }
        var built = [Float](repeating: 0, count: count)
        for row in 1..<max(1, height - 1) {
            let rowBase = row * width
            for column in 1..<max(1, width - 1) {
                let pixel = rowBase + column
                let distance = corrected[pixel]
                let conf = confidence[pixel]
                guard conf.isFinite, conf >= 1.5, (0.15...12).contains(distance) else { continue }
                let left = corrected[pixel - 1], right = corrected[pixel + 1]
                let above = corrected[pixel - width], below = corrected[pixel + width]
                let nearest = min(left, right, above, below)
                let farthest = max(left, right, above, below)
                if nearest > 0, farthest <= nearest * limit {
                    built[pixel] = distance
                }
            }
        }
        return built
    }

    /// The blocks that the truncation band around each sampled depth pixel touches.
    static func touchedBlocks(
        of view: DepthEstimate, depth: [Float], step: Int, voxelSize: Float, truncation: Float
    ) -> Set<SIMD3<Int32>> {
        let size = view.size
        let width = size.width, height = size.height
        let invBlockSize = 1 / (voxelSize * Float(blockSide))
        let transform = view.frame.transform
        let origin = SIMD3(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
        let intrinsics = view.frame.intrinsics
        let invFx = 1 / intrinsics.x, invFy = 1 / intrinsics.y
        var touched: Set<SIMD3<Int32>> = []
        // Neighboring samples nearly always land in the same blocks, so skip repeated inserts.
        var recent = (SIMD3<Int32>(.max, .max, .max), SIMD3<Int32>(.max, .max, .max), SIMD3<Int32>(.max, .max, .max))
        func insert(_ key: SIMD3<Int32>) {
            guard key != recent.0, key != recent.1, key != recent.2 else { return }
            recent = (key, recent.0, recent.1)
            touched.insert(key)
        }
        for row in stride(from: 1, to: height - 1, by: step) {
            let rowBase = row * width
            let ry = (Float(row) - intrinsics.w) * invFy
            for column in stride(from: 1, to: width - 1, by: step) {
                let pixel = rowBase + column
                let distance = depth[pixel]
                guard distance > 0 else { continue }
                let rx = (Float(column) - intrinsics.z) * invFx
                let ray = transform * SIMD4(rx, ry, 1, 0)
                // Scalar `floor((origin + ray * t) * invBlockSize)`: the same rounding, without generic SIMD conversions.
                func block(_ t: Float) -> SIMD3<Int32> {
                    SIMD3(Int32(((origin.x + ray.x * t) * invBlockSize).rounded(.down)),
                          Int32(((origin.y + ray.y * t) * invBlockSize).rounded(.down)),
                          Int32(((origin.z + ray.z * t) * invBlockSize).rounded(.down)))
                }
                insert(block(distance - truncation))
                insert(block(distance))
                insert(block(distance + truncation))
            }
        }
        return touched
    }

    private static let paddedSide = blockSide + 1
    private static let paddedVolume = paddedSide * paddedSide * paddedSide
    private static let corners: [SIMD3<Int32>] = (0..<8).map {
        SIMD3<Int32>(Int32($0 & 1), Int32($0 >> 1 & 1), Int32($0 >> 2))
    }
    private static let cornerOffsets: [Int] = corners.map {
        Int($0.x) + paddedSide * Int($0.y) + paddedSide * paddedSide * Int($0.z)
    }
    private static let edges: [(Int, Int)] = [
        (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    private static let axes: [(offset: Int, u: SIMD3<Int32>, v: SIMD3<Int32>)] = [
        (1, SIMD3(0, 1, 0), SIMD3(0, 0, 1)),
        (paddedSide, SIMD3(0, 0, 1), SIMD3(1, 0, 0)),
        (paddedSide * paddedSide, SIMD3(1, 0, 0), SIMD3(0, 1, 0)),
    ]

    /// Calls the body with the 8³ voxels of a block, or not at all when the block is not allocated.
    /// Extraction calls it from several threads at once.
    typealias BlockReader = @Sendable (SIMD3<Int32>, (UnsafeBufferPointer<Voxel>) -> Void) -> Void

    /// Fills `result` with one block and one layer of its +X, +Y, and +Z neighbors (9³ voxels).
    /// Unobserved voxels (or those below `minimumWeight`) have `weight == 0`.
    private static func fillPadded(
        _ key: SIMD3<Int32>, minimumWeight: Float, into result: inout [Voxel], blocks: BlockReader
    ) {
        let side = Self.blockSide, padded = Self.paddedSide
        let empty = Voxel()
        result.withUnsafeMutableBufferPointer { dst in
            dst.initialize(repeating: empty)
            // Fill the 8x8x8 interior from the center block directly.
            blocks(key) { src in
                for z in 0..<side {
                    let srcZ = z * side * side
                    let dstZ = z * padded * padded
                    for y in 0..<side {
                        let srcRow = srcZ + y * side
                        let dstRow = dstZ + y * padded
                        for x in 0..<side {
                            let voxel = src[srcRow + x]
                            if voxel.weight >= minimumWeight { dst[dstRow + x] = voxel }
                        }
                    }
                }
            }
            // Fill the +X, +Y, +Z boundary slices from the 7 neighboring blocks.
            for corner in 1..<8 {
                let ox = corner & 1, oy = (corner >> 1) & 1, oz = (corner >> 2) & 1
                let offset = SIMD3<Int32>(Int32(ox), Int32(oy), Int32(oz))
                let xRange = ox == 0 ? 0..<side : side..<padded
                let yRange = oy == 0 ? 0..<side : side..<padded
                let zRange = oz == 0 ? 0..<side : side..<padded
                blocks(key &+ offset) { src in
                    for z in zRange {
                        let sz = z - oz * side
                        let srcZ = sz * side * side
                        let dstZ = z * padded * padded
                        for y in yRange {
                            let sy = y - oy * side
                            let srcRow = srcZ + sy * side
                            let dstRow = dstZ + y * padded
                            for x in xRange {
                                let sx = x - ox * side
                                let voxel = src[srcRow + sx]
                                if voxel.weight >= minimumWeight { dst[dstRow + x] = voxel }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Extracts the surface with naive surface nets: one vertex per cell that the
    /// surface crosses, and one quad per crossed voxel edge.
    func mesh(minimumWeight: Float = 0.3) -> Mesh {
        let blocks = self.blocks
        return Self.surfaceNets(keys: blocks.keys, voxelSize: voxelSize, minimumWeight: minimumWeight) { key, body in
            blocks[key]?.withUnsafeBufferPointer(body)
        }
    }

    /// One block's share of the surface: its vertices in cell order, and the voxel edges it crosses.
    private struct BlockSurface: Sendable {
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        /// Bit `x + 8y` of lane `z` is set when the cell at `(x, y, z)` has a vertex.
        var occupied = SIMD8<UInt64>()
        /// Crossed voxel edges in face order, packed as `(x + 8y + 64z) << 3 | axis << 1 | inside`.
        var edges: [UInt16] = []
    }

    /// Surface nets over any sparse block storage, so CPU and GPU volumes share one extractor.
    ///
    /// Blocks are processed in parallel in two passes. The first places each block's vertices and
    /// records its crossed edges; the second, after a prefix sum gives every block its first vertex
    /// index, joins each crossed edge to the four cells around it, reading the vertices of the
    /// neighboring blocks on the -X, -Y, and -Z sides. Blocks are concatenated in z, y, x order,
    /// so the mesh is the same on every run.
    static func surfaceNets(
        keys: some Collection<SIMD3<Int32>>, voxelSize: Float, minimumWeight: Float, blocks: BlockReader
    ) -> Mesh {
        // The same order as `MetalTSDFVolume.keys`.
        let keys = keys.sorted { a, b in a.z != b.z ? a.z < b.z : a.y != b.y ? a.y < b.y : a.x < b.x }
        guard !keys.isEmpty else { return Mesh() }

        // Vertices and crossed edges, one block at a time.
        let surfaces = forEachBlock(count: keys.count) { index, voxels in
            blockSurface(keys[index], voxelSize: voxelSize, minimumWeight: minimumWeight, voxels: &voxels, blocks: blocks)
        }

        var firstVertex = [UInt32](repeating: 0, count: keys.count)
        var vertexCount = 0
        for (index, surface) in surfaces.enumerated() {
            firstVertex[index] = UInt32(vertexCount)
            vertexCount += surface.positions.count
        }
        let occupied = surfaces.map(\.occupied)
        var slots: [SIMD3<Int32>: Int] = [:]
        slots.reserveCapacity(keys.count)
        for (index, key) in keys.enumerated() { slots[key] = index }

        // Faces: each crossed voxel edge joins the four cells around it.
        let faces = forEachBlock(count: keys.count) { [firstVertex, slots] index, _ in
            blockFaces(index, key: keys[index], edges: surfaces[index].edges, slots: slots,
                       occupied: occupied, firstVertex: firstVertex)
        }

        var mesh = Mesh()
        mesh.positions.reserveCapacity(vertexCount)
        mesh.normals.reserveCapacity(vertexCount)
        mesh.colors.reserveCapacity(vertexCount)
        mesh.indices.reserveCapacity(faces.reduce(0) { $0 + $1.count })
        for (surface, indices) in zip(surfaces, faces) {
            mesh.positions += surface.positions
            mesh.normals += surface.normals
            mesh.colors += surface.colors
            mesh.indices += indices
        }
        return mesh
    }

    /// Calls `body` for every block index on all cores and returns the results in index order.
    /// Each chunk of blocks reuses one padded 9³ scratch volume.
    private static func forEachBlock<Result>(
        count: Int, _ body: @Sendable (Int, inout [Voxel]) -> Result
    ) -> [Result] {
        let chunks = min(count, ProcessInfo.processInfo.activeProcessorCount * 8)
        return [Result](unsafeUninitializedCapacity: count) { buffer, initialized in
            nonisolated(unsafe) let results = buffer
            DispatchQueue.concurrentPerform(iterations: chunks) { chunk in
                var voxels = [Voxel](repeating: Voxel(), count: Self.paddedVolume)
                for index in (chunk * count / chunks)..<((chunk + 1) * count / chunks) {
                    (results.baseAddress! + index).initialize(to: body(index, &voxels))
                }
            }
            initialized = count
        }
    }

    /// Places one vertex in every cell of the block whose eight corners are all observed and
    /// change sign, and records the voxel edges with a sign change.
    private static func blockSurface(
        _ key: SIMD3<Int32>, voxelSize: Float, minimumWeight: Float, voxels: inout [Voxel], blocks: BlockReader
    ) -> BlockSurface {
        let side = Self.blockSide, stride = Self.paddedSide
        let corners = Self.corners
        let cornerOffsets = Self.cornerOffsets
        let edges = Self.edges
        let axes = Self.axes
        fillPadded(key, minimumWeight: minimumWeight, into: &voxels, blocks: blocks)
        var surface = BlockSurface()
        let base = key &* Int32(side)
        voxels.withUnsafeBufferPointer { voxels in
            withUnsafeTemporaryAllocation(of: Voxel.self, capacity: 8) { values in
                for z in 0..<side {
                    let zBase = stride * stride * z
                    for y in 0..<side {
                        let yBase = zBase + stride * y
                        for x in 0..<side {
                            let origin = yBase + x
                            let cellIndex = x + side * y + side * side * z
                            let voxel = voxels[origin]
                            if voxel.weight >= minimumWeight {
                                let inside = voxel.distance < 0
                                for (axisIndex, axis) in axes.enumerated() {
                                    let next = voxels[origin + axis.offset]
                                    guard next.weight >= minimumWeight, (next.distance < 0) != inside else { continue }
                                    surface.edges.append(UInt16(cellIndex << 3 | axisIndex << 1 | (inside ? 1 : 0)))
                                }
                            }

                            var complete = true
                            var negative = 0
                            for corner in 0..<8 {
                                let voxel = voxels[origin + cornerOffsets[corner]]
                                if voxel.weight < minimumWeight {
                                    complete = false
                                    break
                                }
                                values[corner] = voxel
                                if voxel.distance < 0 { negative += 1 }
                            }
                            guard complete, negative > 0, negative < 8 else { continue }
                            var sum = SIMD3<Float>.zero
                            var color = SIMD3<Float>.zero
                            var crossings: Float = 0
                            for (a, b) in edges where (values[a].distance < 0) != (values[b].distance < 0) {
                                let t = values[a].distance / (values[a].distance - values[b].distance)
                                sum += SIMD3<Float>(corners[a]) + t * SIMD3<Float>(corners[b] &- corners[a])
                                if values[a].colorWeight > 0, values[b].colorWeight > 0 {
                                    color += values[a].color + t * (values[b].color - values[a].color)
                                } else if values[a].colorWeight > 0 {
                                    color += values[a].color
                                } else {
                                    color += values[b].color
                                }
                                crossings += 1
                            }
                            let cell = base &+ SIMD3(Int32(x), Int32(y), Int32(z))
                            // The gradient of the distance field points away from the surface.
                            let d0 = values[0].distance, d1 = values[1].distance, d2 = values[2].distance, d3 = values[3].distance
                            let d4 = values[4].distance, d5 = values[5].distance, d6 = values[6].distance, d7 = values[7].distance
                            let gradient = SIMD3<Float>(
                                d1 + d3 + d5 + d7 - d0 - d2 - d4 - d6,
                                d2 + d3 + d6 + d7 - d0 - d1 - d4 - d5,
                                d4 + d5 + d6 + d7 - d0 - d1 - d2 - d3
                            )
                            surface.occupied[z] |= 1 << UInt64(x + side * y)
                            surface.positions.append((SIMD3<Float>(cell) + 0.5 + sum / crossings) * voxelSize)
                            surface.normals.append(simd_length(gradient) > 0 ? simd_normalize(gradient) : SIMD3(0, 0, -1))
                            let rgb = color / crossings
                            surface.colors.append(SIMD3(UInt8(clamping: Int(rgb.x.rounded())), UInt8(clamping: Int(rgb.y.rounded())),
                                                        UInt8(clamping: Int(rgb.z.rounded()))))
                        }
                    }
                }
            }
        }
        return surface
    }

    /// Two triangles for every crossed edge of the block whose four surrounding cells all have
    /// vertices, wound so their front faces the empty side.
    private static func blockFaces(
        _ index: Int, key: SIMD3<Int32>, edges: [UInt16], slots: [SIMD3<Int32>: Int],
        occupied: [SIMD8<UInt64>], firstVertex: [UInt32]
    ) -> [UInt32] {
        guard !edges.isEmpty else { return [] }
        // Cells at -1 along an axis belong to the block on that side: neighbor `1` is -X, `2` -Y, `4` -Z.
        var neighbors = SIMD8<Int32>(repeating: -1)
        neighbors[0] = Int32(index)
        for corner in 1..<8 {
            neighbors[corner] = Int32(slots[key &- Self.corners[corner]] ?? -1)
        }
        /// The global index of the vertex in the cell at a block-local coordinate in `-1..<8`.
        func vertex(_ cell: SIMD3<Int32>) -> UInt32? {
            let block = Int(neighbors[(cell.x < 0 ? 1 : 0) | (cell.y < 0 ? 2 : 0) | (cell.z < 0 ? 4 : 0)])
            guard block >= 0 else { return nil }
            let lanes = occupied[block]
            let lane = Int(cell.z & 7)
            let bit: UInt64 = 1 << UInt64((cell.x & 7) + 8 * (cell.y & 7))
            guard lanes[lane] & bit != 0 else { return nil }
            var rank = (lanes[lane] & (bit &- 1)).nonzeroBitCount
            for previous in 0..<lane { rank += lanes[previous].nonzeroBitCount }
            return firstVertex[block] + UInt32(rank)
        }
        var indices: [UInt32] = []
        indices.reserveCapacity(edges.count * 6)
        let axes = Self.axes
        for edge in edges {
            let cell = Int32(edge >> 3)
            let coordinate = SIMD3(cell & 7, (cell >> 3) & 7, cell >> 6)
            let inside = edge & 1 != 0
            let axis = axes[Int(edge >> 1) & 3]
            guard let a = vertex(coordinate), let b = vertex(coordinate &- axis.u),
                  let c = vertex(coordinate &- axis.u &- axis.v), let d = vertex(coordinate &- axis.v)
            else { continue }
            if inside {
                indices.append(a); indices.append(b); indices.append(c)
                indices.append(a); indices.append(c); indices.append(d)
            } else {
                indices.append(a); indices.append(c); indices.append(b)
                indices.append(a); indices.append(d); indices.append(c)
            }
        }
        return indices
    }
}

struct LiveKey: Hashable {
    let window: Int
    let frame: Int
}

struct LiveSurface {
    var volume: TSDFVolume
    var integrated: Set<LiveKey> = []
    var windowsSinceRebuild = 0
}

extension ScanFusion {
    /// A mesh of the live scan, updated with only the estimates added since the last call.
    /// Estimates whose alignment changed later are folded in by a periodic rebuild (accelerated on Metal).
    public func liveMesh(voxelSize: Float = 0.03) throws -> Mesh {
        let keys = views.map { LiveKey(window: $0.window, frame: $0.frame.id) }
        // Alignment keeps adjusting earlier estimates, so start over now and then.
        // Scale the rebuild interval with scan length so long scans don't thrash full rebuilds.
        // Move ownership out of `live` so integrating mutates the block map in place.
        let rebuildInterval = max(6, views.count / 12)
        let reusable = live.flatMap { $0.volume.voxelSize == voxelSize && $0.windowsSinceRebuild < rebuildInterval ? $0 : nil }
        live = nil

        if reusable == nil, views.count >= 12, let metal = MetalTSDFIntegrator.shared,
           let gpuVolume = try metal.integrate(views, voxelSize: voxelSize) {
            live = LiveSurface(volume: gpuVolume.cpuVolume(), integrated: Set(keys), windowsSinceRebuild: 1)
            return gpuVolume.mesh()
        }

        var surface = reusable ?? LiveSurface(volume: TSDFVolume(voxelSize: voxelSize))
        defer { live = surface }
        for (key, view) in zip(keys, views) where !surface.integrated.contains(key) {
            try Task.checkCancellation()
            surface.volume.integrate(view)
            surface.integrated.insert(key)
        }
        surface.windowsSinceRebuild += 1
        return surface.volume.mesh()
    }

    /// Builds the mesh with precomputed metric depths and an optional shared keyframe color sampler.
    func mesh(
        voxelSize: Float?, backend: TSDFBackend, filteredDepths: [[Float]]?, sampler: BestViewSampler? = nil,
        grazingWeights: [[Float]]? = nil
    ) throws -> Mesh {
        let size = voxelSize ?? (views.first.map { $0.size.pixelCount > ModelInput.previewSize.pixelCount ? 0.015 : 0.03 } ?? 0.03)
        var result: Mesh
        if backend == .automatic, let metal = MetalTSDFIntegrator.shared,
           let volume = try metal.integrate(views, precomputedDepths: filteredDepths, grazingWeights: grazingWeights,
                                            voxelSize: size) {
            result = volume.mesh()
        } else {
            var volume = TSDFVolume(voxelSize: size)
            for (index, view) in views.enumerated() {
                try Task.checkCancellation()
                volume.integrate(view, precomputedDepth: filteredDepths?[index], grazingWeights: grazingWeights?[index])
            }
            result = volume.mesh()
        }
        let colorSampler = sampler ?? BestViewSampler(estimates: views)
        colorSampler.colorVertices(of: &result)
        return result
    }
}
