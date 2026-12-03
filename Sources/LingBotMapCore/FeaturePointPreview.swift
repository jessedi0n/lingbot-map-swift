import Foundation
import simd

/// Accumulates sparse tracked 3D feature points (such as ARKit's `rawFeaturePoints`)
/// into a lightweight, voxel-deduplicated preview cloud while LingBot runs in the background.
public struct FeaturePointPreview: Sendable {
    private struct Cell: Hashable {
        let x: Int32
        let y: Int32
        let z: Int32

        init?(_ point: SIMD3<Float>, size: Float) {
            let scaled = point / size
            guard scaled.x.isFinite, scaled.y.isFinite, scaled.z.isFinite,
                  abs(scaled.x) < 10_000, abs(scaled.y) < 10_000, abs(scaled.z) < 10_000 else { return nil }
            (x, y, z) = (Int32(floor(scaled.x)), Int32(floor(scaled.y)), Int32(floor(scaled.z)))
        }
    }

    private let voxelSize: Float
    private let maxPoints: Int
    private var cells: [Cell: SIMD3<Float>] = [:]
    private var hasChanged = false

    public init(voxelSize: Float = 0.04, maxPoints: Int = 6_000) {
        self.voxelSize = voxelSize
        self.maxPoints = maxPoints
    }

    public var count: Int { cells.count }

    public mutating func reset() {
        cells.removeAll(keepingCapacity: true)
        hasChanged = false
    }

    /// Inserts scene-space feature points, deduplicated on the voxel grid.
    public mutating func add(_ points: some Sequence<SIMD3<Float>>) {
        for point in points {
            guard let cell = Cell(point, size: voxelSize) else { continue }
            if cells[cell] != nil {
                cells[cell] = point
                hasChanged = true
            } else if cells.count < maxPoints {
                cells[cell] = point
                hasChanged = true
            }
        }
    }

    /// Builds a `PointCloud` if enough points have accumulated and new points arrived since the last snapshot.
    public mutating func makePointCloud() -> PointCloud? {
        guard hasChanged, cells.count >= 100 else { return nil }
        hasChanged = false
        let colored = cells.values.map { position in
            // Subtle cool tint shaded by height (Y is down in scene coordinates) so depth is readable.
            let shade = min(max(0.55 - position.y * 0.15, 0.3), 0.85)
            let r = UInt8(clamping: Int((shade * 185).rounded()))
            let g = UInt8(clamping: Int((shade * 220).rounded()))
            let b = UInt8(clamping: Int((shade * 255).rounded()))
            return ColoredPoint(position: position, rgb: SIMD3(r, g, b))
        }
        return try? PointCloud(points: colored)
    }
}
