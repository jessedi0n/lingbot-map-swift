import Foundation
import simd

/// One colored 3D point in scene coordinates.
public struct ColoredPoint: Sendable {
    public let position: SIMD3<Float>
    public let rgb: SIMD3<UInt8>

    public init(position: SIMD3<Float>, rgb: SIMD3<UInt8>) {
        self.position = position
        self.rgb = rgb
    }
}

/// Colored points in scene coordinates: X right, Y down along gravity, Z forward.
public struct PointCloud: Identifiable, Sendable {
    public let id = UUID()
    public let points: [ColoredPoint]
    /// Center of the central 96% of points on each axis.
    public let center: SIMD3<Float>
    /// Half the diagonal of that central box.
    public let radius: Float

    public init(points: [ColoredPoint]) throws(ReconstructionError) {
        guard points.count >= 100 else { throw .invalidGeometry }
        let count = points.count
        let low = count * 2 / 100
        let high = min(count - 1, count * 98 / 100)
        let x = points.map(\.position.x).sorted()
        let y = points.map(\.position.y).sorted()
        let z = points.map(\.position.z).sorted()
        let minimum = SIMD3(x[low], y[low], z[low])
        let maximum = SIMD3(x[high], y[high], z[high])
        let radius = simd_length(maximum - minimum) / 2
        guard radius.isFinite, radius > 0 else { throw .invalidGeometry }
        self.points = points
        self.center = (maximum + minimum) / 2
        self.radius = radius
    }
}
