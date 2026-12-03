import Foundation
import Testing
import simd
@testable import LingBotMapCore

@Suite struct DepthRefinementTests {
    @Test func smoothsNoisyWallWithoutMovingThePlane() {
        let side = 96
        let target: Float = 2
        var state: UInt32 = 23
        let depth = (0..<(side * side)).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return target + (Float(state >> 8) / Float(1 << 23) - 1) * 0.02
        }
        let rgb = [UInt8](repeating: 128, count: depth.count * 4)
        let refined = DepthRefiner.refine(depth: depth, rgb: rgb, side: side)

        func rms(_ values: [Float]) -> Float {
            sqrt(values.reduce(0) { $0 + pow($1 - target, 2) } / Float(values.count))
        }
        func mean(_ values: [Float]) -> Float { values.reduce(0, +) / Float(values.count) }

        let before = rms(depth), after = rms(refined)
        #expect(after < before * 0.6)
        #expect(abs(mean(refined) - mean(depth)) < 0.0001)
        #expect(abs(mean(refined) - target) < 0.0003)
        print(String(format: "Flat wall RMS %.6f -> %.6f mm, mean %.6f -> %.6f m",
                     before * 1_000, after * 1_000, mean(depth), mean(refined)))
    }

    @Test func preservesDepthAndColorStepsAndInvalidPixels() {
        let side = 12
        let count = side * side
        var rgb = [UInt8](repeating: 0, count: count * 3)
        var depth = [Float](repeating: 3, count: count)
        var shallowStep = [Float](repeating: 1.53, count: count)
        for pixel in depth.indices {
            let foreground = pixel % side < side / 2
            rgb[pixel * 3 + (foreground ? 0 : 2)] = 255
            if foreground {
                depth[pixel] = 1.5
                shallowStep[pixel] = 1.5
            }
        }
        depth[4 * side + 5] = 0
        depth[5 * side + 6] = -1
        depth[6 * side + 6] = .infinity
        #expect(DepthRefiner.refine(depth: depth, rgb: rgb, side: side) == depth)
        let uniform = [UInt8](repeating: 128, count: rgb.count)
        #expect(DepthRefiner.refine(depth: depth, rgb: uniform, side: side) == depth)
        #expect(DepthRefiner.refine(depth: shallowStep, rgb: rgb, side: side) == shallowStep)
        #expect(DepthRefiner.refine(depth: shallowStep, rgb: uniform, side: side) != shallowStep)
    }

    @Test func downweightsAnEightyDegreeWall() {
        let side = 17
        let center = side / 2
        let focal: Float = 200
        let intrinsics = SIMD4<Float>(focal, focal, Float(center), Float(center))
        let count = side * side
        let pixel = center * side + center
        var frontal = [Float](repeating: 2, count: count)
        frontal[0] = 0
        let direct = DepthRefiner.grazingWeights(depth: frontal, side: side, intrinsics: intrinsics)
        let angle: Float = 80 * .pi / 180
        let slanted = (0..<count).map { index in
            2 / (1 + tan(angle) * Float(index % side - center) / focal)
        }
        let grazing = DepthRefiner.grazingWeights(depth: slanted, side: side, intrinsics: intrinsics)

        #expect(direct[0] == 0)
        #expect(abs(direct[pixel] - 1) < 0.0001)
        #expect(abs(grazing[pixel] - cos(angle)) < 0.0001)
        #expect(grazing[pixel] < 0.25)
    }

    @Test(.enabled(if: MetalTSDFIntegrator.isAvailable, "Needs a Metal device"))
    func scanFusionProducesIdenticalRefinedRoomGeometryOnCPUAndMetal() async throws {
        let views = MetalTSDFTests.cornerViews(count: 6, noise: 0.008)
        let fusion = ScanFusion()
        for start in stride(from: 0, to: views.count, by: 3) {
            let window = views[start..<(start + 3)]
            let observations = window.map { view in
                DepthObservation(
                    rgb: view.depth.rgb, size: view.size, depth: view.depth.depth, confidence: view.depth.confidence,
                    translation: view.frame.position, rotation: view.depth.rotation, fieldOfView: view.depth.fieldOfView
                )
            }
            try await fusion.register(frames: window.map(\.frame), depth: observations)
        }
        #expect(await fusion.mappedFrameIDs.count == views.count)
        _ = try await fusion.refine()

        let voxelSize: Float = 0.03
        let baselineStarted = ContinuousClock.now
        let baseline = try await fusion.mesh(voxelSize: voxelSize)
        let baselineElapsed = baselineStarted.duration(to: .now)
        let refinedStarted = ContinuousClock.now
        let (metal, depthTime) = try await fusion.meshWithTiming(voxelSize: voxelSize, depthRefinement: .init())
        let refinedElapsed = refinedStarted.duration(to: .now)
        let cpu = try await fusion.mesh(voxelSize: voxelSize, backend: .cpu, depthRefinement: .init())
        #expect(metal.triangleCount > 5_000)
        let changed = metal.positions != baseline.positions
        let sameIndices = metal.indices == cpu.indices
        let samePositions = metal.positions == cpu.positions
        #expect(changed)
        #expect(sameIndices)
        #expect(samePositions)

        let room = MetalTSDFTests.Room()
        func report(_ label: String, mesh: Mesh, elapsed: Duration) {
            func surfaceError(_ point: SIMD3<Float>) -> Float {
                let nearest = simd_clamp(point, room.minimum, room.maximum)
                return nearest == point ? room.surfaceError(point) : simd_distance(point, nearest)
            }
            let corner = mesh.positions.filter {
                abs($0.x - room.maximum.x) <= 0.2 && abs($0.z - room.maximum.z) <= 0.2
            }
            let errors = corner.map(surfaceError).sorted()
            #expect(errors.count > 100)
            guard !errors.isEmpty else { return }
            let rms = sqrt(errors.reduce(0) { $0 + $1 * $1 } / Float(errors.count))
            print(String(format: "Synthetic %@: %d vertices, %d triangles, %d corner vertices, corner median / p95 / RMS %.6f / %.6f / %.6f mm",
                         label, mesh.positions.count, mesh.triangleCount, errors.count,
                         errors[errors.count / 2] * 1_000, errors[errors.count * 95 / 100] * 1_000, rms * 1_000)
                  + ", mesh time \(elapsed)")

            // Sample the central meter of the true edge to expose gaps that vertex-to-surface error misses.
            let distances = (-50...50).map { centimeter in
                let point = SIMD3(room.maximum.x, Float(centimeter) / 100, room.maximum.z)
                return corner.reduce(Float.infinity) { min($0, simd_distance_squared($1, point)) }
            }.sorted()
            print(String(format: "Synthetic %@ true edge to nearest vertex median / p95 %.6f / %.6f mm",
                         label, sqrt(distances[50]) * 1_000, sqrt(distances[95]) * 1_000))
        }
        report("baseline", mesh: baseline, elapsed: baselineElapsed)
        report("refined", mesh: metal, elapsed: refinedElapsed)
        if let depthTime { print("Synthetic depth refinement: \(depthTime)") }
    }
}
