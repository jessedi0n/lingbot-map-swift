import LingBotMapCore
import simd

/// Texels per meter of surface, averaged over the whole atlas.
func texelDensity(_ textured: TexturedMesh) -> Double {
    let mesh = textured.mesh
    let size = SIMD2<Double>(Double(textured.textureWidth), Double(textured.textureHeight))
    var surface = 0.0
    var texels = 0.0
    for t in 0..<mesh.triangleCount {
        let p0 = mesh.positions[Int(mesh.indices[t * 3])]
        let p1 = mesh.positions[Int(mesh.indices[t * 3 + 1])]
        let p2 = mesh.positions[Int(mesh.indices[t * 3 + 2])]
        surface += Double(simd_length(simd_cross(p1 - p0, p2 - p0))) / 2
        let u0 = SIMD2<Double>(textured.uvs[t * 3]) * size
        let u1 = SIMD2<Double>(textured.uvs[t * 3 + 1]) * size
        let u2 = SIMD2<Double>(textured.uvs[t * 3 + 2]) * size
        let e1 = u1 - u0, e2 = u2 - u0
        texels += abs(e1.x * e2.y - e1.y * e2.x) / 2
    }
    return surface > 0 ? (texels / surface).squareRoot() : 0
}

/// Distances from every original mesh vertex used by a triangle to the nearest simplified triangle,
/// searched within one 5 cm grid cell (anything farther counts as 5 cm).
struct MeshDeviation {
    let distances: [Float]

    init(original: Mesh, simplified: Mesh) {
        let cell: Float = 0.05
        var grid: [SIMD3<Int32>: [Int32]] = [:]
        for t in 0..<simplified.triangleCount {
            let p0 = simplified.positions[Int(simplified.indices[t * 3])]
            let p1 = simplified.positions[Int(simplified.indices[t * 3 + 1])]
            let p2 = simplified.positions[Int(simplified.indices[t * 3 + 2])]
            let lo = SIMD3<Int32>(floor(simd_min(p0, simd_min(p1, p2)) / cell))
            let hi = SIMD3<Int32>(floor(simd_max(p0, simd_max(p1, p2)) / cell))
            for z in lo.z...hi.z { for y in lo.y...hi.y { for x in lo.x...hi.x {
                grid[SIMD3(x, y, z), default: []].append(Int32(t))
            } } }
        }
        var used = [Bool](repeating: false, count: original.positions.count)
        for index in original.indices { used[Int(index)] = true }
        var distances: [Float] = []
        distances.reserveCapacity(original.positions.count)
        for (v, p) in original.positions.enumerated() where used[v] {
            let c = SIMD3<Int32>(floor(p / cell))
            var best = cell
            for dz in -1...1 { for dy in -1...1 { for dx in -1...1 {
                for t in grid[c &+ SIMD3(Int32(dx), Int32(dy), Int32(dz))] ?? [] {
                    let i = Int(t) * 3
                    let q = Self.closestPoint(p, simplified.positions[Int(simplified.indices[i])],
                                              simplified.positions[Int(simplified.indices[i + 1])],
                                              simplified.positions[Int(simplified.indices[i + 2])])
                    best = min(best, simd_distance(p, q))
                }
            } } }
            distances.append(best)
        }
        self.distances = distances.sorted()
    }

    var summary: String {
        guard !distances.isEmpty else { return "deviation: no vertices" }
        func percentile(_ q: Double) -> Float { distances[min(Int(Double(distances.count) * q), distances.count - 1)] }
        let within = distances.count { $0 <= 0.002 }
        let mean = distances.reduce(0, +) / Float(distances.count)
        return String(format: "deviation of original vertices from simplified surface: mean %.2f mm, median %.2f mm, p95 %.2f mm, p99 %.2f mm, max %.1f mm; %.1f%% within 2 mm",
                      mean * 1000, percentile(0.5) * 1000, percentile(0.95) * 1000, percentile(0.99) * 1000,
                      (distances.last ?? 0) * 1000, 100 * Double(within) / Double(distances.count))
    }

    /// Closest point on triangle `abc` to `p` (Ericson, Real-Time Collision Detection 5.1.5).
    static func closestPoint(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> SIMD3<Float> {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0, d2 <= 0 { return a }
        let bp = p - b
        let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0, d4 <= d3 { return b }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0, d1 >= 0, d3 <= 0 { return a + ab * (d1 / (d1 - d3)) }
        let cp = p - c
        let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0, d5 <= d6 { return c }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0, d2 >= 0, d6 <= 0 { return a + ac * (d2 / (d2 - d6)) }
        let va = d3 * d6 - d5 * d4
        if va <= 0, d4 - d3 >= 0, d5 - d6 >= 0 { return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))) }
        let denom = 1 / (va + vb + vc)
        return a + ab * (vb * denom) + ac * (vc * denom)
    }
}
