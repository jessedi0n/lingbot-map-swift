import simd

public extension Mesh {
    /// Returns an error-bounded simplification of the mesh using Garland–Heckbert quadric error metric
    /// (QEM) edge collapses.
    ///
    /// Each vertex carries the area-weighted plane quadric of the original triangles it stands for, plus
    /// penalty planes along open borders so holes and scan edges neither shrink nor tear. Edges collapse
    /// cheapest first to the quadric-optimal position. A collapse is rejected when it would flip or
    /// degenerate a neighboring triangle, break manifold topology, or move the merged vertex more than
    /// `maxError` (area-weighted RMS distance) away from either endpoint's original surface. Flat walls and
    /// floors collapse into large triangles, while ridges, corners, and furniture keep their shape.
    ///
    /// The result is deterministic, keeps the surviving vertices and triangles in their original order and
    /// winding, blends vertex colors of merged endpoints, and recomputes smooth area-weighted normals.
    ///
    /// - Parameters:
    ///   - maxError: Largest allowed RMS distance, in meters, between a merged vertex and the original
    ///     surface it replaces. Pass `0` to return the mesh unchanged.
    ///   - minTriangleRatio: Simplification stops once the triangle count reaches this fraction of the input.
    func simplified(maxError: Float = 0.002, minTriangleRatio: Float = 0.15) -> Mesh {
        let vertexCount = positions.count
        guard maxError > 0, maxError.isFinite, triangleCount > 0, vertexCount < Int(Int32.max),
              normals.count == vertexCount,
              indices.allSatisfy({ Int($0) < vertexCount }) else { return self }
        let ratio = minTriangleRatio.isFinite ? min(max(minTriangleRatio, 0), 1) : 0
        var simplifier = QuadricSimplifier(mesh: self, maxError: Double(maxError))
        simplifier.collapse(downTo: Int(Float(triangleCount) * ratio))
        return simplifier.makeMesh(from: self)
    }
}

/// A symmetric 4×4 plane quadric stored as its 10 unique coefficients.
private struct Quadric {
    var a2 = 0.0, ab = 0.0, ac = 0.0, ad = 0.0
    var b2 = 0.0, bc = 0.0, bd = 0.0
    var c2 = 0.0, cd = 0.0
    var d2 = 0.0

    init() {}

    /// The weighted squared distance to the plane `n · p + d = 0` (`n` unit length).
    init(normal n: SIMD3<Double>, distance d: Double, weight w: Double) {
        a2 = w * n.x * n.x; ab = w * n.x * n.y; ac = w * n.x * n.z; ad = w * n.x * d
        b2 = w * n.y * n.y; bc = w * n.y * n.z; bd = w * n.y * d
        c2 = w * n.z * n.z; cd = w * n.z * d
        d2 = w * d * d
    }

    static func += (lhs: inout Quadric, rhs: Quadric) {
        lhs.a2 += rhs.a2; lhs.ab += rhs.ab; lhs.ac += rhs.ac; lhs.ad += rhs.ad
        lhs.b2 += rhs.b2; lhs.bc += rhs.bc; lhs.bd += rhs.bd
        lhs.c2 += rhs.c2; lhs.cd += rhs.cd
        lhs.d2 += rhs.d2
    }

    static func + (lhs: Quadric, rhs: Quadric) -> Quadric {
        var sum = lhs
        sum += rhs
        return sum
    }

    /// `pᵀ A p + 2 bᵀ p + c`, clamped at zero against rounding.
    @inline(__always)
    func error(at p: SIMD3<Double>) -> Double {
        let x = p.x, y = p.y, z = p.z
        let e = x * (a2 * x + 2 * (ab * y + ac * z + ad))
            + y * (b2 * y + 2 * (bc * z + bd))
            + z * (c2 * z + 2 * cd)
            + d2
        return max(e, 0)
    }

    /// `A p + b`, half the gradient of the quadric at `p`.
    @inline(__always)
    func halfGradient(at p: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(a2 * p.x + ab * p.y + ac * p.z + ad,
              ab * p.x + b2 * p.y + bc * p.z + bd,
              ac * p.x + bc * p.y + c2 * p.z + cd)
    }

    /// The point minimizing the quadric, or `nil` when the planes don't pin down a point.
    func minimizer() -> SIMD3<Double>? {
        let adj00 = b2 * c2 - bc * bc
        let adj01 = ac * bc - ab * c2
        let adj02 = ab * bc - ac * b2
        let det = a2 * adj00 + ab * adj01 + ac * adj02
        let trace = a2 + b2 + c2
        guard trace > 0, det > 1e-6 * trace * trace * trace else { return nil }
        let adj11 = a2 * c2 - ac * ac
        let adj12 = ab * ac - a2 * bc
        let adj22 = a2 * b2 - ab * ab
        let invDet = 1 / det
        return -SIMD3(adj00 * ad + adj01 * bd + adj02 * cd,
                      adj01 * ad + adj11 * bd + adj12 * cd,
                      adj02 * ad + adj12 * bd + adj22 * cd) * invDet
    }
}

/// Garland–Heckbert edge-collapse simplification over an indexed triangle mesh.
private struct QuadricSimplifier {
    private struct Candidate {
        var cost: Float
        var a: Int32
        var b: Int32
        var versionA: UInt32
        var versionB: UInt32
    }

    /// Boundary penalty plane weight, relative to the squared border edge length.
    private static let boundaryWeight = 4.0
    /// Rejects collapses that turn a neighboring face by more than about 78°.
    private static let minNormalDot: Float = 0.2

    private let maxCost: Double
    private var positions: [SIMD3<Float>]
    private var colors: [SIMD3<Float>]
    private var quadrics: [Quadric]
    private var areas: [Double]
    private var triangles: [Int32]
    private var triangleAlive: [Bool]
    private(set) var aliveTriangles = 0
    private var vertexAlive: [Bool]
    private var locked: [Bool]
    private var boundary: [Bool]
    private var version: [UInt32]
    /// Per-vertex incident triangle lists in `refs`, rebuilt for the kept vertex on every collapse.
    private var refStart: [Int32]
    private var refCount: [Int32]
    private var refs: [Int32]
    private var heap: [Candidate] = []
    private var scratchA: [Int32] = []
    private var scratchB: [Int32] = []
    /// +1 when triangle winding agrees with the input vertex normals, -1 otherwise.
    private var orientation: Float = 1

    init(mesh: Mesh, maxError: Double) {
        let vertexCount = mesh.positions.count
        let triangleCount = mesh.triangleCount
        maxCost = maxError * maxError
        positions = mesh.positions
        colors = mesh.colors.count == vertexCount
            ? mesh.colors.map { SIMD3<Float>(Float($0.x), Float($0.y), Float($0.z)) }
            : [SIMD3<Float>](repeating: .zero, count: vertexCount)
        quadrics = [Quadric](repeating: Quadric(), count: vertexCount)
        areas = [Double](repeating: 0, count: vertexCount)
        triangles = mesh.indices.map { Int32(bitPattern: $0) }
        triangleAlive = [Bool](repeating: false, count: triangleCount)
        vertexAlive = [Bool](repeating: true, count: vertexCount)
        locked = [Bool](repeating: false, count: vertexCount)
        boundary = [Bool](repeating: false, count: vertexCount)
        version = [UInt32](repeating: 0, count: vertexCount)
        refStart = [Int32](repeating: 0, count: vertexCount)
        refCount = [Int32](repeating: 0, count: vertexCount)
        refs = []

        // 1. Area-weighted face quadrics and winding orientation.
        var windingAgreement: Float = 0
        for t in 0..<triangleCount {
            let i0 = Int(triangles[t * 3]), i1 = Int(triangles[t * 3 + 1]), i2 = Int(triangles[t * 3 + 2])
            guard i0 != i1, i1 != i2, i0 != i2 else { continue }
            triangleAlive[t] = true
            aliveTriangles += 1
            refCount[i0] += 1; refCount[i1] += 1; refCount[i2] += 1
            let p0 = SIMD3<Double>(positions[i0]), p1 = SIMD3<Double>(positions[i1]), p2 = SIMD3<Double>(positions[i2])
            let cross = simd_cross(p1 - p0, p2 - p0)
            let length = simd_length(cross)
            windingAgreement += simd_dot(SIMD3<Float>(cross), mesh.normals[i0] + mesh.normals[i1] + mesh.normals[i2])
            guard length > 1e-14 else { continue }
            let normal = cross / length
            let area = length * 0.5
            let plane = Quadric(normal: normal, distance: -simd_dot(normal, p0), weight: area)
            quadrics[i0] += plane; quadrics[i1] += plane; quadrics[i2] += plane
            areas[i0] += area; areas[i1] += area; areas[i2] += area
        }
        orientation = windingAgreement < 0 ? -1 : 1

        // 2. Vertex → triangle adjacency (CSR, with slack for rebuilt lists).
        var offset: Int32 = 0
        for v in 0..<vertexCount {
            refStart[v] = offset
            offset += refCount[v]
            refCount[v] = 0
        }
        refs = [Int32](repeating: 0, count: Int(offset))
        refs.reserveCapacity(Int(offset) * 3)
        for t in 0..<triangleCount where triangleAlive[t] {
            for corner in 0..<3 {
                let v = Int(triangles[t * 3 + corner])
                refs[Int(refStart[v] + refCount[v])] = Int32(t)
                refCount[v] += 1
            }
        }

        // 3. Unique edges: lock non-manifold ones, add penalty planes along open borders.
        var edgeA: [Int32] = []
        var edgeB: [Int32] = []
        edgeA.reserveCapacity(triangleCount * 3 / 2 + 16)
        edgeB.reserveCapacity(triangleCount * 3 / 2 + 16)
        var local: [(other: Int32, count: Int32, triangle: Int32)] = []
        for v in 0..<vertexCount {
            local.removeAll(keepingCapacity: true)
            let start = Int(refStart[v])
            for r in start..<(start + Int(refCount[v])) {
                let t = Int(refs[r])
                for corner in 0..<3 {
                    let other = triangles[t * 3 + corner]
                    guard Int(other) > v else { continue }
                    if let slot = local.firstIndex(where: { $0.other == other }) {
                        local[slot].count += 1
                    } else {
                        local.append((other, 1, Int32(t)))
                    }
                }
            }
            for entry in local {
                let o = Int(entry.other)
                if entry.count > 2 {
                    locked[v] = true
                    locked[o] = true
                } else if entry.count == 1 {
                    boundary[v] = true
                    boundary[o] = true
                    addBorderPlane(v, o, triangle: Int(entry.triangle))
                }
                edgeA.append(Int32(v))
                edgeB.append(entry.other)
            }
        }

        // 4. Seed the heap with every edge already below the error bound.
        heap.reserveCapacity(edgeA.count)
        for e in edgeA.indices {
            let a = edgeA[e], b = edgeB[e]
            guard !locked[Int(a)], !locked[Int(b)] else { continue }
            let candidate = evaluate(Int(a), Int(b))
            guard candidate.cost <= maxCost else { continue }
            heap.append(Candidate(cost: Float(candidate.cost), a: a, b: b, versionA: 0, versionB: 0))
        }
        if heap.count > 1 {
            for i in stride(from: heap.count / 2 - 1, through: 0, by: -1) { siftDown(i) }
        }
    }

    /// A plane through the border edge `a`–`b`, perpendicular to its triangle, keeps the border in place.
    private mutating func addBorderPlane(_ a: Int, _ b: Int, triangle t: Int) {
        let p0 = SIMD3<Double>(positions[Int(triangles[t * 3])])
        let p1 = SIMD3<Double>(positions[Int(triangles[t * 3 + 1])])
        let p2 = SIMD3<Double>(positions[Int(triangles[t * 3 + 2])])
        let faceCross = simd_cross(p1 - p0, p2 - p0)
        let pa = SIMD3<Double>(positions[a]), pb = SIMD3<Double>(positions[b])
        let edge = pb - pa
        let edgeLengthSquared = simd_length_squared(edge)
        let planeCross = simd_cross(edge, faceCross)
        let planeLength = simd_length(planeCross)
        guard edgeLengthSquared > 1e-14, planeLength > 1e-14 else { return }
        let normal = planeCross / planeLength
        let plane = Quadric(normal: normal, distance: -simd_dot(normal, pa), weight: Self.boundaryWeight * edgeLengthSquared)
        quadrics[a] += plane
        quadrics[b] += plane
    }

    // MARK: - Cost

    /// The larger of both endpoints' area-normalized (RMS²) errors at `p`.
    @inline(__always)
    private func cost(_ a: Int, _ b: Int, at p: SIMD3<Double>) -> Double {
        let areaA = areas[a], areaB = areas[b]
        var worst = 0.0
        if areaA > 1e-14 { worst = max(worst, quadrics[a].error(at: p) / areaA) }
        if areaB > 1e-14 { worst = max(worst, quadrics[b].error(at: p) / areaB) }
        if areaA <= 1e-14, areaB <= 1e-14 { worst = (quadrics[a] + quadrics[b]).error(at: p) }
        return worst
    }

    /// The cheapest collapse target for edge `a`–`b` and its cost.
    private func evaluate(_ a: Int, _ b: Int) -> (cost: Double, target: SIMD3<Float>) {
        let pa = SIMD3<Double>(positions[a]), pb = SIMD3<Double>(positions[b])
        let edge = pb - pa
        let edgeLengthSquared = simd_length_squared(edge)
        let merged = quadrics[a] + quadrics[b]

        // Best point on the edge segment (always available).
        let curvature = simd_dot(edge, merged.halfGradient(at: edge) - merged.halfGradient(at: .zero))
        let slope = simd_dot(merged.halfGradient(at: pa), edge)
        let t = curvature > 1e-20 ? min(max(-slope / curvature, 0), 1) : 0.5
        var target = pa + edge * t
        var best = cost(a, b, at: target)

        // Quadric optimum, if well conditioned and close to the edge.
        if let optimum = merged.minimizer(),
           simd_length_squared(optimum - (pa + pb) * 0.5) <= edgeLengthSquared {
            let optimumCost = cost(a, b, at: optimum)
            if optimumCost < best {
                best = optimumCost
                target = optimum
            }
        }
        return (best, SIMD3<Float>(target))
    }

    // MARK: - Collapse loop

    mutating func collapse(downTo targetTriangles: Int) {
        while aliveTriangles > targetTriangles, let top = popMin() {
            let a = Int(top.a), b = Int(top.b)
            guard vertexAlive[a], vertexAlive[b], version[a] == top.versionA, version[b] == top.versionB else { continue }
            let candidate = evaluate(a, b)
            guard candidate.cost <= maxCost,
                  topologyAllowsCollapse(a, b),
                  !wouldFlip(moving: a, other: b, to: candidate.target),
                  !wouldFlip(moving: b, other: a, to: candidate.target) else { continue }
            let keep = min(a, b), remove = max(a, b)
            merge(keep: keep, remove: remove, target: candidate.target)
            pushEdges(of: keep)
        }
    }

    /// Collects the distinct neighbors of `v` (excluding `excluded`) into `out` and counts triangles that contain `excluded`.
    private func neighbors(of v: Int, excluding excluded: Int, into out: inout [Int32]) -> Int {
        out.removeAll(keepingCapacity: true)
        var shared = 0
        let start = Int(refStart[v])
        for r in start..<(start + Int(refCount[v])) {
            let t = Int(refs[r])
            guard triangleAlive[t] else { continue }
            var containsExcluded = false
            for corner in 0..<3 {
                let other = triangles[t * 3 + corner]
                if Int(other) == excluded { containsExcluded = true; continue }
                if Int(other) == v || out.contains(other) { continue }
                out.append(other)
            }
            if containsExcluded { shared += 1 }
        }
        return shared
    }

    /// Link condition: the endpoints may only share the opposite vertices of their shared triangles.
    /// Also keeps borders from pinching and small components from vanishing.
    private mutating func topologyAllowsCollapse(_ a: Int, _ b: Int) -> Bool {
        // Borrow the scratch buffers without copying them.
        var neighborsA: [Int32] = [], neighborsB: [Int32] = []
        swap(&neighborsA, &scratchA)
        swap(&neighborsB, &scratchB)
        defer {
            swap(&neighborsA, &scratchA)
            swap(&neighborsB, &scratchB)
        }
        let shared = neighbors(of: a, excluding: b, into: &neighborsA)
        guard shared == 1 || shared == 2 else { return false }
        // Two border vertices joined through the interior would pinch the surface.
        if boundary[a], boundary[b], shared != 1 { return false }
        _ = neighbors(of: b, excluding: a, into: &neighborsB)
        // Every triangle of both endpoints is shared: the collapse would erase a whole small component
        // (or fold a tetrahedron), so keep it.
        if neighborsA.count == shared, neighborsB.count == shared { return false }
        var common = 0
        for n in neighborsA where neighborsB.contains(n) { common += 1 }
        return common == shared
    }

    /// Whether moving `v` to `target` flips or degenerates any of its triangles not shared with `other`.
    private func wouldFlip(moving v: Int, other: Int, to target: SIMD3<Float>) -> Bool {
        let start = Int(refStart[v])
        for r in start..<(start + Int(refCount[v])) {
            let t = Int(refs[r])
            guard triangleAlive[t] else { continue }
            let i0 = Int(triangles[t * 3]), i1 = Int(triangles[t * 3 + 1]), i2 = Int(triangles[t * 3 + 2])
            if i0 == other || i1 == other || i2 == other { continue }
            let p0 = positions[i0], p1 = positions[i1], p2 = positions[i2]
            let before = simd_cross(p1 - p0, p2 - p0)
            let q0 = i0 == v ? target : p0
            let q1 = i1 == v ? target : p1
            let q2 = i2 == v ? target : p2
            let after = simd_cross(q1 - q0, q2 - q0)
            let lengthBefore = simd_length(before), lengthAfter = simd_length(after)
            guard lengthBefore > 0 else { continue }
            if lengthAfter <= lengthBefore * 1e-3 { return true }
            if simd_dot(before, after) < Self.minNormalDot * lengthBefore * lengthAfter { return true }
        }
        return false
    }

    private mutating func merge(keep: Int, remove: Int, target: SIMD3<Float>) {
        let areaKeep = areas[keep], areaRemove = areas[remove]
        let total = areaKeep + areaRemove
        let weightRemove = Float(total > 0 ? areaRemove / total : 0.5)
        colors[keep] += (colors[remove] - colors[keep]) * weightRemove
        positions[keep] = target
        quadrics[keep] += quadrics[remove]
        areas[keep] = total
        boundary[keep] = boundary[keep] || boundary[remove]
        vertexAlive[remove] = false
        version[keep] &+= 1

        let newStart = refs.count
        let removeStart = Int(refStart[remove])
        for r in removeStart..<(removeStart + Int(refCount[remove])) {
            let t = Int(refs[r])
            guard triangleAlive[t] else { continue }
            let base = t * 3
            if Int(triangles[base]) == keep || Int(triangles[base + 1]) == keep || Int(triangles[base + 2]) == keep {
                triangleAlive[t] = false
                aliveTriangles -= 1
                continue
            }
            for corner in 0..<3 where Int(triangles[base + corner]) == remove {
                triangles[base + corner] = Int32(keep)
            }
            refs.append(Int32(t))
        }
        let keepStart = Int(refStart[keep])
        for r in keepStart..<(keepStart + Int(refCount[keep])) where triangleAlive[Int(refs[r])] {
            refs.append(refs[r])
        }
        refStart[keep] = Int32(newStart)
        refCount[keep] = Int32(refs.count - newStart)
        refCount[remove] = 0
    }

    private mutating func pushEdges(of v: Int) {
        var around: [Int32] = []
        swap(&around, &scratchA)
        defer { swap(&around, &scratchA) }
        _ = neighbors(of: v, excluding: -1, into: &around)
        for n32 in around {
            let n = Int(n32)
            guard !locked[n] else { continue }
            let candidate = evaluate(v, n)
            guard candidate.cost <= maxCost else { continue }
            push(Candidate(cost: Float(candidate.cost), a: Int32(v), b: n32, versionA: version[v], versionB: version[n]))
        }
    }

    // MARK: - Binary min-heap

    private mutating func push(_ candidate: Candidate) {
        heap.append(candidate)
        var child = heap.count - 1
        while child > 0 {
            let parent = (child - 1) / 2
            guard heap[child].cost < heap[parent].cost else { break }
            heap.swapAt(child, parent)
            child = parent
        }
    }

    private mutating func popMin() -> Candidate? {
        guard let last = heap.popLast() else { return nil }
        guard !heap.isEmpty else { return last }
        let top = heap[0]
        heap[0] = last
        siftDown(0)
        return top
    }

    private mutating func siftDown(_ index: Int) {
        var parent = index
        let count = heap.count
        while true {
            let left = parent * 2 + 1
            guard left < count else { return }
            let right = left + 1
            let child = right < count && heap[right].cost < heap[left].cost ? right : left
            guard heap[child].cost < heap[parent].cost else { return }
            heap.swapAt(child, parent)
            parent = child
        }
    }

    // MARK: - Output

    /// Compacts surviving vertices and triangles in their original order and recomputes smooth normals.
    func makeMesh(from source: Mesh) -> Mesh {
        let vertexCount = positions.count
        var remap = [Int32](repeating: -1, count: vertexCount)
        for t in triangleAlive.indices where triangleAlive[t] {
            for corner in 0..<3 { remap[Int(triangles[t * 3 + corner])] = 0 }
        }
        var result = Mesh()
        var next: Int32 = 0
        for v in 0..<vertexCount where remap[v] == 0 {
            remap[v] = next
            next += 1
        }
        let hasColors = source.colors.count == vertexCount
        result.positions.reserveCapacity(Int(next))
        result.colors.reserveCapacity(hasColors ? Int(next) : 0)
        for v in 0..<vertexCount where remap[v] >= 0 {
            result.positions.append(positions[v])
            if hasColors {
                let c = colors[v]
                result.colors.append(SIMD3(UInt8(clamping: Int(c.x.rounded())),
                                           UInt8(clamping: Int(c.y.rounded())),
                                           UInt8(clamping: Int(c.z.rounded()))))
            }
        }
        result.indices.reserveCapacity(aliveTriangles * 3)
        var accumulated = [SIMD3<Float>](repeating: .zero, count: Int(next))
        for t in triangleAlive.indices where triangleAlive[t] {
            let i0 = Int(remap[Int(triangles[t * 3])])
            let i1 = Int(remap[Int(triangles[t * 3 + 1])])
            let i2 = Int(remap[Int(triangles[t * 3 + 2])])
            result.indices.append(UInt32(i0)); result.indices.append(UInt32(i1)); result.indices.append(UInt32(i2))
            // The cross product's length is twice the area, so normals are area weighted.
            let p0 = result.positions[i0]
            let faceNormal = simd_cross(result.positions[i1] - p0, result.positions[i2] - p0)
            accumulated[i0] += faceNormal; accumulated[i1] += faceNormal; accumulated[i2] += faceNormal
        }
        result.normals.reserveCapacity(Int(next))
        for v in 0..<vertexCount where remap[v] >= 0 {
            let sum = accumulated[Int(remap[v])] * orientation
            let length = simd_length(sum)
            result.normals.append(length > 1e-20 ? sum / length : source.normals[v])
        }
        return result
    }
}
