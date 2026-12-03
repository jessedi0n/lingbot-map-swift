import Foundation
import Testing
import simd
@testable import LingBotMapCore

/// Builds welded test meshes out of regular grids.
struct GridMeshBuilder {
    private(set) var mesh = Mesh()
    private var lookup: [SIMD3<Int32>: UInt32] = [:]

    /// Adds an `n × n` quad grid spanning `origin + i·u + j·v`, wound so faces point along `cross(u, v)`.
    mutating func addGrid(n: Int, origin: SIMD3<Float>, u: SIMD3<Float>, v: SIMD3<Float>,
                          color: SIMD3<UInt8> = SIMD3(128, 128, 128)) {
        let normal = simd_normalize(simd_cross(u, v))
        func vertex(_ i: Int, _ j: Int) -> UInt32 {
            let p = origin + u * Float(i) + v * Float(j)
            let key = SIMD3<Int32>((p * 100_000).rounded(.toNearestOrEven))
            if let index = lookup[key] {
                mesh.normals[Int(index)] = simd_normalize(mesh.normals[Int(index)] + normal)
                return index
            }
            let index = UInt32(mesh.positions.count)
            mesh.positions.append(p)
            mesh.normals.append(normal)
            mesh.colors.append(color)
            lookup[key] = index
            return index
        }
        for j in 0..<n {
            for i in 0..<n {
                let a = vertex(i, j), b = vertex(i + 1, j), c = vertex(i + 1, j + 1), d = vertex(i, j + 1)
                mesh.indices += [a, b, d, b, c, d]
            }
        }
    }
}

@Suite struct MeshSimplifierTests {
    private func faceNormal(_ mesh: Mesh, _ t: Int) -> SIMD3<Float> {
        let p0 = mesh.positions[Int(mesh.indices[t * 3])]
        let p1 = mesh.positions[Int(mesh.indices[t * 3 + 1])]
        let p2 = mesh.positions[Int(mesh.indices[t * 3 + 2])]
        return simd_cross(p1 - p0, p2 - p0)
    }

    @Test func flatPlaneCollapsesWithinBounds() {
        // 20 × 20 grid (800 triangles) of 1.5 cm cells on the floor, faces pointing up (+Y here).
        var builder = GridMeshBuilder()
        builder.addGrid(n: 20, origin: SIMD3(-0.15, 0.4, -0.15), u: SIMD3(0, 0, 0.015), v: SIMD3(0.015, 0, 0))
        let mesh = builder.mesh
        #expect(mesh.triangleCount == 800)

        let simplified = mesh.simplified(maxError: 0.002)
        #expect(simplified.triangleCount < mesh.triangleCount * 3 / 10)
        #expect(simplified.triangleCount > 0)
        #expect(simplified.normals.count == simplified.positions.count)
        #expect(simplified.colors.count == simplified.positions.count)
        // Every vertex stays on the plane, and the border keeps its full extent.
        #expect(simplified.positions.allSatisfy { abs($0.y - 0.4) < 0.001 })
        let lo = simplified.positions.reduce(SIMD3<Float>(repeating: .infinity)) { simd_min($0, $1) }
        let hi = simplified.positions.reduce(SIMD3<Float>(repeating: -.infinity)) { simd_max($0, $1) }
        #expect(abs(lo.x + 0.15) < 1e-4 && abs(lo.z + 0.15) < 1e-4)
        #expect(abs(hi.x - 0.15) < 1e-4 && abs(hi.z - 0.15) < 1e-4)
        // Total area is unchanged, so nothing shrank or tore.
        let area = (0..<simplified.triangleCount).reduce(Float(0)) { $0 + simd_length(faceNormal(simplified, $1)) / 2 }
        #expect(abs(area - 0.09) < 1e-4)
        // No flipped faces, and recomputed normals point the same way as the input.
        #expect((0..<simplified.triangleCount).allSatisfy { faceNormal(simplified, $0).y > 0 })
        #expect(simplified.normals.allSatisfy { $0.y > 0.99 })
    }

    @Test func roomCornerKeepsRidge() {
        // Floor (normal +Y) meets a wall (normal +Z) along the X axis.
        var builder = GridMeshBuilder()
        builder.addGrid(n: 20, origin: .zero, u: SIMD3(0, 0, 0.015), v: SIMD3(0.015, 0, 0), color: SIMD3(200, 40, 40))
        builder.addGrid(n: 20, origin: .zero, u: SIMD3(0.015, 0, 0), v: SIMD3(0, 0.015, 0), color: SIMD3(40, 40, 200))
        let mesh = builder.mesh
        #expect(mesh.triangleCount == 1600)

        let simplified = mesh.simplified(maxError: 0.002)
        #expect(simplified.triangleCount < mesh.triangleCount / 2)

        // Every vertex and triangle stays on the floor or the wall: no triangle cuts across the corner.
        func distanceToCorner(_ p: SIMD3<Float>) -> Float { min(abs(p.y), abs(p.z)) }
        #expect(simplified.positions.allSatisfy { distanceToCorner($0) < 0.002 })
        for t in 0..<simplified.triangleCount {
            let corners = (0..<3).map { simplified.positions[Int(simplified.indices[t * 3 + $0])] }
            let onFloor = corners.allSatisfy { abs($0.y) < 0.002 }
            let onWall = corners.allSatisfy { abs($0.z) < 0.002 }
            #expect(onFloor || onWall)
            // Zero flipped normals: floor faces point up, wall faces point into the room.
            let n = faceNormal(simplified, t)
            #expect(onFloor ? n.y > 0 : n.z > 0)
        }
        // The ridge still spans the full width.
        let ridge = simplified.positions.filter { abs($0.y) < 0.002 && abs($0.z) < 0.002 }
        #expect(ridge.contains { abs($0.x) < 1e-4 })
        #expect(ridge.contains { abs($0.x - 0.3) < 1e-4 })
        // Colors come from the input, not from nowhere.
        #expect(simplified.colors.allSatisfy { $0.y == 40 })
    }

    @Test func zeroErrorKeepsMeshAndOutputIsDeterministic() {
        var builder = GridMeshBuilder()
        builder.addGrid(n: 12, origin: .zero, u: SIMD3(0, 0, 0.015), v: SIMD3(0.015, 0, 0))
        builder.addGrid(n: 12, origin: .zero, u: SIMD3(0.015, 0, 0), v: SIMD3(0, 0.015, 0))
        let mesh = builder.mesh
        let unchanged = mesh.simplified(maxError: 0)
        #expect(unchanged.indices == mesh.indices)
        #expect(unchanged.positions == mesh.positions)

        let first = mesh.simplified()
        let second = mesh.simplified()
        #expect(first.indices == second.indices)
        #expect(first.positions == second.positions)
        // A collapse removes up to two triangles, so the count can land one below the floor.
        #expect(first.triangleCount >= Int(Float(mesh.triangleCount) * 0.15) - 1)
    }
}
