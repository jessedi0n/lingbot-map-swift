import Darwin
import Foundation
import Testing
import simd
@testable import LingBotMapCore

/// Compares the Metal compute TSDF with the CPU `TSDFVolume` on synthetic rooms with known geometry.
@Suite(.enabled(if: MetalTSDFIntegrator.isAvailable, "Needs a Metal device"))
struct MetalTSDFTests {
    /// The inside of a box room, in scene coordinates with Y down.
    struct Room: Sendable {
        var minimum = SIMD3<Float>(-2, -1.2, -2.5)
        var maximum = SIMD3<Float>(1.3, 1.3, 2.5)

        /// Distance along a ray from inside the room to the first wall.
        func hit(origin: SIMD3<Float>, direction: SIMD3<Float>) -> Float {
            var nearest = Float.infinity
            for axis in 0..<3 where direction[axis] != 0 {
                let bound = direction[axis] > 0 ? maximum[axis] : minimum[axis]
                let t = (bound - origin[axis]) / direction[axis]
                if t > 0 { nearest = min(nearest, t) }
            }
            return nearest
        }

        /// Distance from a point to the nearest wall, floor, or ceiling plane.
        func surfaceError(_ point: SIMD3<Float>) -> Float {
            let below = point - minimum, above = maximum - point
            return min(simd_reduce_min(simd_abs(below)), simd_reduce_min(simd_abs(above)))
        }

        /// A distinct checkerboard color per wall.
        func color(at point: SIMD3<Float>) -> SIMD3<UInt8> {
            let cell = SIMD3<Int32>(floor(point / 0.2))
            let bright = (cell.x &+ cell.y &+ cell.z) & 1 == 0
            let wall = abs(point.x - maximum.x) < 0.01 ? 0 : abs(point.z - maximum.z) < 0.01 ? 1 : 2
            let base: [SIMD3<UInt8>] = [SIMD3(220, 60, 40), SIMD3(40, 200, 80), SIMD3(60, 80, 220)]
            return bright ? base[wall] : base[wall] / 2
        }
    }

    /// A camera at `position` turned by `yaw` around the vertical axis (0 looks along +Z).
    static func transform(position: SIMD3<Float>, yaw: Float, pitch: Float = 0) -> simd_float4x4 {
        let rotation = simd_float3x3(simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: pitch, axis: SIMD3(1, 0, 0)))
        return simd_float4x4(
            SIMD4(rotation.columns.0, 0), SIMD4(rotation.columns.1, 0), SIMD4(rotation.columns.2, 0), SIMD4(position, 1)
        )
    }

    /// A perfect depth estimate of the room from one camera, with optional depth noise.
    static func view(_ room: Room, id: Int, transform: simd_float4x4, side: Int, noise: Float = 0) -> DepthEstimate {
        view(room, id: id, transform: transform, size: FrameSize(square: side), noise: noise)
    }

    static func view(_ room: Room, id: Int, transform: simd_float4x4, size: FrameSize, noise: Float = 0) -> DepthEstimate {
        let focal = Float(size.shortEdge) * 0.9
        let intrinsics = SIMD4(focal, focal, Float(size.width - 1) / 2, Float(size.height - 1) / 2)
        let origin = SIMD3(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)
        var depth = [Float](repeating: 0, count: size.pixelCount)
        var rgb = [UInt8](repeating: 255, count: size.pixelCount * 4)
        var random = SplitMix(seed: UInt64(id + 1))
        for row in 0..<size.height {
            for column in 0..<size.width {
                let ray = SIMD4((Float(column) - intrinsics.z) / intrinsics.x, (Float(row) - intrinsics.w) / intrinsics.y, 1, 0)
                let world = transform * ray
                let direction = SIMD3(world.x, world.y, world.z)
                // `ray` has unit camera Z, so the hit distance is the depth along the camera axis.
                let t = room.hit(origin: origin, direction: direction)
                let pixel = row * size.width + column
                depth[pixel] = t * (1 + noise * random.normal())
                let color = room.color(at: origin + direction * t)
                rgb[pixel * 4] = color.x
                rgb[pixel * 4 + 1] = color.y
                rgb[pixel * 4 + 2] = color.z
            }
        }
        let frame = ScanFrame(id: id, rgb: rgb, size: size, transform: transform, intrinsics: intrinsics)
        let observation = DepthObservation(
            rgb: rgb, size: size, depth: depth, confidence: [Float](repeating: 3, count: size.pixelCount),
            translation: .zero, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
        )
        return DepthEstimate(image: MatchImage(frame), depth: observation, window: id / 3,
                             correction: DepthCorrection(size: size, scale: 1), anchors: [], isAnchored: true)
    }

    /// Views sweeping across the far right corner of the room.
    static func cornerViews(side: Int = ModelInput.previewSide, count: Int = 8, noise: Float = 0) -> [DepthEstimate] {
        cornerViews(size: FrameSize(square: side), count: count, noise: noise)
    }

    static func cornerViews(size: FrameSize, count: Int = 8, noise: Float = 0) -> [DepthEstimate] {
        (0..<count).map { index in
            let fraction = Float(index) / Float(max(count - 1, 1))
            let position = SIMD3<Float>(-0.6 + 0.5 * fraction, 0.1 * sin(fraction * 3), -0.4 + 0.2 * fraction)
            return view(Room(), id: index, transform: transform(position: position, yaw: 0.2 + 0.5 * fraction,
                                                                pitch: 0.08 * cos(fraction * 4)),
                        size: size, noise: noise)
        }
    }

    static func cpuVolume(_ views: [DepthEstimate], voxelSize: Float) -> TSDFVolume {
        var volume = TSDFVolume(voxelSize: voxelSize)
        for view in views { volume.integrate(view) }
        return volume
    }

    static func median(_ values: [Float]) -> Float {
        let sorted = values.sorted()
        return sorted.isEmpty ? .infinity : sorted[sorted.count / 2]
    }

    @Test(arguments: [ModelInput.previewSize, FrameSize(width: 224, height: 168), FrameSize(width: 168, height: 224)])
    func matchesCPUGeometryOnARoomCorner(_ size: FrameSize) throws {
        let views = Self.cornerViews(size: size, noise: 0.002)
        let voxelSize: Float = 0.02
        let cpu = Self.cpuVolume(views, voxelSize: voxelSize)
        let gpu = try #require(try MetalTSDFIntegrator.shared?.integrate(views, voxelSize: voxelSize))

        // Same blocks, and voxels equal up to float rounding.
        #expect(Set(gpu.keys) == Set(cpu.blocks.keys))
        let gpuBlocks = gpu.cpuVolume().blocks
        var maxDistance: Float = 0, maxColor: Float = 0, maxWeight: Float = 0, mismatched = 0
        for (key, voxels) in cpu.blocks {
            guard let other = gpuBlocks[key] else { continue }
            for (a, b) in zip(voxels, other) {
                if (a.weight > 0) != (b.weight > 0) { mismatched += 1; continue }
                guard a.weight > 0 else { continue }
                maxDistance = max(maxDistance, abs(a.distance - b.distance))
                maxWeight = max(maxWeight, abs(a.weight - b.weight))
                if a.colorWeight > 0 { maxColor = max(maxColor, simd_reduce_max(simd_abs(a.color - b.color))) }
            }
        }
        // The kernel rounds like the CPU, so voxels agree exactly in practice; allow for rare pixel ties.
        let observed = cpu.blocks.values.reduce(0) { $0 + $1.count { $0.weight > 0 } }
        #expect(mismatched * 10_000 <= observed, "\(mismatched) of \(observed) voxels observed differently")
        #expect(maxDistance < 1e-5 && maxWeight < 1e-4 && maxColor < 0.01,
                "max differences: distance \(maxDistance), weight \(maxWeight), color \(maxColor)")

        let cpuMesh = cpu.mesh()
        let gpuMesh = gpu.mesh()
        #expect(cpuMesh.triangleCount > 5_000)
        let vertexDifference = abs(cpuMesh.positions.count - gpuMesh.positions.count)
        let triangleDifference = abs(cpuMesh.triangleCount - gpuMesh.triangleCount)
        #expect(vertexDifference * 1_000 <= cpuMesh.positions.count, "\(cpuMesh.positions.count) vs \(gpuMesh.positions.count) vertices")
        #expect(triangleDifference * 1_000 <= cpuMesh.triangleCount, "\(cpuMesh.triangleCount) vs \(gpuMesh.triangleCount) triangles")
        #expect(gpuMesh.normals.count == gpuMesh.positions.count && gpuMesh.colors.count == gpuMesh.positions.count)

        // Both meshes lie on the walls to the same sub-millimeter accuracy.
        let room = Room()
        let cpuError = Self.median(cpuMesh.positions.map(room.surfaceError))
        let gpuError = Self.median(gpuMesh.positions.map(room.surfaceError))
        #expect(gpuError < 0.003, "median GPU surface error \(gpuError * 1000) mm")
        #expect(abs(gpuError - cpuError) < 0.0001, "median surface error CPU \(cpuError * 1000) mm, GPU \(gpuError * 1000) mm")

        // Vertices sit at the same places with the same colors.
        func quantized(_ point: SIMD3<Float>) -> SIMD3<Int32> { SIMD3<Int32>((point * 2_000).rounded(.toNearestOrAwayFromZero)) }
        var cpuColors: [SIMD3<Int32>: SIMD3<UInt8>] = [:]
        for (position, color) in zip(cpuMesh.positions, cpuMesh.colors) { cpuColors[quantized(position)] = color }
        var matched = 0, sameColor = 0
        for (position, color) in zip(gpuMesh.positions, gpuMesh.colors) {
            guard let other = cpuColors[quantized(position)] else { continue }
            matched += 1
            let difference = SIMD3<Int16>(truncatingIfNeeded: color) &- SIMD3<Int16>(truncatingIfNeeded: other)
            if simd_reduce_max(simd_abs(difference)) <= 1 { sameColor += 1 }
        }
        #expect(matched * 100 >= gpuMesh.positions.count * 99, "\(matched) of \(gpuMesh.positions.count) vertices matched")
        #expect(sameColor * 100 >= matched * 99, "\(sameColor) of \(matched) vertex colors matched")
    }

    /// Splitting the upload into many command buffers must not change a single voxel.
    @Test func chunkedUploadIsDeterministic() throws {
        let views = Self.cornerViews(count: 6)
        let whole = try #require(try MetalTSDFIntegrator.shared?.integrate(views, voxelSize: 0.03))
        let chunked = try #require(try MetalTSDFIntegrator(maxChunkBytes: 1).integrate(views, voxelSize: 0.03))
        #expect(whole.keys == chunked.keys)
        // Keys are sorted, so the mesh is the same on every run.
        #expect(whole.mesh().positions == chunked.mesh().positions)
        for key in whole.keys {
            var same = false
            whole.withBlock(key) { a in
                chunked.withBlock(key) { b in
                    same = a.elementsEqual(b) { $0.distance == $1.distance && $0.weight == $1.weight
                        && $0.color == $1.color && $0.colorWeight == $1.colorWeight }
                }
            }
            #expect(same, "block \(key) differs")
        }
    }

    /// Parallel extraction gives the same mesh, in the same order, for GPU and CPU storage of the same blocks.
    @Test func surfaceNetsAreDeterministic() throws {
        let views = Self.cornerViews(side: ModelInput.detailSide, count: 6, noise: 0.002)
        let gpu = try #require(try MetalTSDFIntegrator.shared?.integrate(views, voxelSize: 0.015))
        let mesh = gpu.mesh()
        #expect(mesh.triangleCount > 10_000)
        for other in [gpu.mesh(), gpu.cpuVolume().mesh()] {
            #expect(other.positions == mesh.positions && other.normals == mesh.normals)
            #expect(other.colors == mesh.colors && other.indices == mesh.indices)
        }
        // Every triangle joins three distinct vertices.
        for triangle in stride(from: 0, to: mesh.indices.count, by: 3) {
            let a = mesh.indices[triangle], b = mesh.indices[triangle + 1], c = mesh.indices[triangle + 2]
            #expect(a != b && b != c && a != c && max(a, b, c) < UInt32(mesh.positions.count))
        }
    }

    /// Empty-space rays looking past a nearer surface must not smear their background color onto it.
    @Test func emptySpaceRaysDoNotSmearSurfaceColorOnGPU() throws {
        let side = ModelInput.previewSide
        let intrinsics = SIMD4<Float>(200, 200, Float(side - 1) / 2, Float(side - 1) / 2)
        func wall(id: Int, depth: Float, color: SIMD3<UInt8>) -> DepthEstimate {
            var rgb = [UInt8](repeating: 255, count: side * side * 4)
            for pixel in 0..<(side * side) {
                rgb[pixel * 4] = color.x; rgb[pixel * 4 + 1] = color.y; rgb[pixel * 4 + 2] = color.z
            }
            let frame = ScanFrame(id: id, rgb: rgb, transform: matrix_identity_float4x4, intrinsics: intrinsics)
            let observation = DepthObservation(
                rgb: rgb, side: side, depth: [Float](repeating: depth, count: side * side),
                confidence: [Float](repeating: 3, count: side * side), translation: .zero,
                rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
            )
            return DepthEstimate(image: MatchImage(frame), depth: observation, window: id,
                                 correction: DepthCorrection(side: side, scale: 1), anchors: [], isAnchored: true)
        }
        // A red wall at 2 m, then a blue background at 4 m seen straight through it.
        let views = [wall(id: 0, depth: 2, color: SIMD3(240, 20, 20)), wall(id: 1, depth: 4, color: SIMD3(20, 20, 240))]
        let gpu = try #require(try MetalTSDFIntegrator.shared?.integrate(views, voxelSize: 0.02))
        let volume = gpu.cpuVolume()
        let blockSize = volume.voxelSize * Float(TSDFVolume.blockSide)
        let nearWall = volume.blocks
            .filter { Float($0.key.z) * blockSize < 3.0 }
            .values.flatMap { $0 }
            .filter { $0.weight > 0 && abs($0.distance) < 0.25 && $0.colorWeight > 0 }
        #expect(!nearWall.isEmpty)
        #expect(nearWall.allSatisfy { $0.color.x > 200 && $0.color.z < 60 })
        let cpu = Self.cpuVolume(views, voxelSize: 0.02)
        let cpuColored = cpu.blocks.values.reduce(0) { $0 + $1.count { $0.colorWeight > 0 } }
        let gpuColored = volume.blocks.values.reduce(0) { $0 + $1.count { $0.colorWeight > 0 } }
        #expect(cpuColored == gpuColored)
        // The extracted red wall is red, the blue background stays blue, exactly like the CPU mesh.
        let mesh = gpu.mesh(), cpuMesh = cpu.mesh()
        let near = zip(mesh.positions, mesh.colors).filter { $0.0.z < 3 }.map(\.1)
        let far = zip(mesh.positions, mesh.colors).filter { $0.0.z >= 3 }.map(\.1)
        #expect(near.count > 1_000 && far.count > 1_000)
        #expect(near.allSatisfy { $0.x > 200 && $0.z < 60 })
        #expect(far.allSatisfy { $0.z > 200 && $0.x < 60 })
        #expect(mesh.positions.count == cpuMesh.positions.count && mesh.triangleCount == cpuMesh.triangleCount)
    }

    /// Sub-centimeter voxels on full-resolution views integrate without blowing up memory.
    @Test(.serialized, arguments: [Float(0.01), 0.008])
    func subCentimeterVoxels(voxelSize: Float) throws {
        let views = Self.cornerViews(side: ModelInput.detailSide, count: 12, noise: 0.001)
        let before = Self.footprint()
        let gpu = try #require(try MetalTSDFIntegrator.shared?.integrate(views, voxelSize: voxelSize))
        let mesh = gpu.mesh()
        let growth = Self.footprint() - before
        let voxelBytes = gpu.blockCount * TSDFVolume.blockVolume * MemoryLayout<TSDFVolume.Voxel>.stride
        #expect(mesh.triangleCount > 100_000, "\(mesh.triangleCount) triangles")
        let error = Self.median(mesh.positions.map(Room().surfaceError))
        #expect(error < voxelSize * 0.15, "median surface error \(error * 1000) mm")
        // The volume dominates: no second copy of the voxels and bounded view uploads.
        #expect(growth < Int64(voxelBytes) + (400 << 20),
                "footprint grew \(growth >> 20) MB for \(voxelBytes >> 20) MB of voxels in \(gpu.blockCount) blocks")
    }

    /// Process memory footprint in bytes, as the system accounts it for jetsam.
    static func footprint() -> Int64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Int64(info.phys_footprint) : 0
    }

    /// CPU vs Metal timings on a synthetic 120-view room. Run with `LINGBOT_TSDF_BENCHMARK=1`.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["LINGBOT_TSDF_BENCHMARK"] != nil))
    func benchmarkSyntheticRoom() throws {
        let side = ModelInput.detailSide
        let room = Room()
        let views = (0..<120).map { index in
            let angle = Float(index) / 120 * 2 * .pi
            let position = SIMD3<Float>(0.5 * sin(angle) - 0.35, 0.05 * sin(angle * 5), 0.5 * cos(angle))
            return Self.view(room, id: index, transform: Self.transform(position: position, yaw: angle, pitch: 0.1 * sin(angle * 3)),
                             side: side, noise: 0.002)
        }
        let depths = views.map(TSDFVolume.filteredDepth(of:))
        func seconds(_ duration: Duration) -> Double {
            Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
        }
        // Compile and warm the pipeline once.
        _ = try MetalTSDFIntegrator.shared?.integrate(Array(views.prefix(3)), voxelSize: 0.03)
        for voxelSize: Float in [0.015, 0.01] {
            let clock = ContinuousClock()
            var started = clock.now
            var cpu = TSDFVolume(voxelSize: voxelSize)
            for (view, depth) in zip(views, depths) { cpu.integrate(view, precomputedDepth: depth) }
            let cpuIntegrate = seconds(started.duration(to: clock.now))
            started = clock.now
            let cpuMesh = cpu.mesh()
            let cpuExtract = seconds(started.duration(to: clock.now))
            cpu = TSDFVolume(voxelSize: voxelSize)

            started = clock.now
            let gpu = try #require(try MetalTSDFIntegrator.shared?.integrate(views, precomputedDepths: depths, voxelSize: voxelSize))
            let gpuIntegrate = seconds(started.duration(to: clock.now))
            started = clock.now
            let gpuMesh = gpu.mesh()
            let gpuExtract = seconds(started.duration(to: clock.now))
            print(String(format: "TSDF %.1f cm, %d views at %d px, %d blocks: CPU integrate %.3f s + extract %.3f s = %.3f s (%d tris); Metal integrate %.3f s + extract %.3f s = %.3f s (%d tris); integrate %.1fx, total %.1fx",
                         voxelSize * 100, views.count, side, gpu.blockCount, cpuIntegrate, cpuExtract, cpuIntegrate + cpuExtract,
                         cpuMesh.triangleCount, gpuIntegrate, gpuExtract, gpuIntegrate + gpuExtract, gpuMesh.triangleCount,
                         cpuIntegrate / gpuIntegrate, (cpuIntegrate + cpuExtract) / (gpuIntegrate + gpuExtract)))
        }
    }
}

/// A small deterministic random source for depth noise.
private struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func uniform() -> Float { Float(next() >> 40) / Float(1 << 24) }

    /// A standard normal sample (Box–Muller).
    mutating func normal() -> Float {
        let u = max(uniform(), 1e-7), v = uniform()
        return sqrt(-2 * log(u)) * cos(2 * .pi * v)
    }
}
