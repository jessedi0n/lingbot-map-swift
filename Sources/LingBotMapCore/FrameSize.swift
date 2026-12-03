import simd

/// Dimensions of a row-major image in pixels.
public struct FrameSize: Hashable, Sendable, Codable, CustomStringConvertible {
    public let width: Int
    public let height: Int

    public init(width: Int, height: Int) {
        self.width = width
        self.height = height
    }

    public init(square side: Int) {
        self.init(width: side, height: side)
    }

    public var pixelCount: Int { width * height }
    public var shortEdge: Int { min(width, height) }
    public var isSquare: Bool { width == height }
    public var description: String { "\(width)×\(height)" }

    /// The centered source rectangle that fills this output size.
    public func cropExtent(in source: SIMD2<Float>) -> SIMD2<Float> {
        let aspect = Float(width) / Float(height)
        return SIMD2(min(source.x, source.y * aspect), min(source.y, source.x / aspect))
    }

    /// Transforms intrinsics from another image on the same optical axis using an aspect-fill crop.
    public func croppingIntrinsics(_ intrinsics: SIMD4<Float>, from source: SIMD2<Float>) -> SIMD4<Float> {
        let crop = cropExtent(in: source)
        let scale = SIMD2(Float(width), Float(height)) / crop
        let center = (SIMD2(intrinsics.z, intrinsics.w) - (source - crop) / 2 + 0.5) * scale - 0.5
        return SIMD4(intrinsics.x * scale.x, intrinsics.y * scale.y, center.x, center.y)
    }
}
