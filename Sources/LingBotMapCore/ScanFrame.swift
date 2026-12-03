import simd

/// One camera view prepared for the model, with its tracked pose.
public struct ScanFrame: Identifiable, Sendable {
    public let id: Int
    /// RGBA pixels, `side` × `side`.
    public let rgb: [UInt8]
    public let side: Int
    /// Camera to scene, for an image camera with X right, Y down, and Z forward.
    public let transform: simd_float4x4
    /// fx, fy, cx, cy in pixels of the square input.
    public let intrinsics: SIMD4<Float>

    public init(id: Int, rgb: [UInt8], side: Int = ModelInput.previewSide, transform: simd_float4x4, intrinsics: SIMD4<Float>) {
        self.id = id
        self.rgb = rgb
        self.side = side
        self.transform = transform
        self.intrinsics = intrinsics
    }

    /// The same view at another input size.
    public func resized(rgb: [UInt8], side target: Int) -> Self {
        let scale = Float(target) / Float(side)
        return Self(id: id, rgb: rgb, side: target, transform: transform, intrinsics: SIMD4(
            intrinsics.x * scale, intrinsics.y * scale,
            (intrinsics.z + 0.5) * scale - 0.5, (intrinsics.w + 0.5) * scale - 0.5
        ))
    }

    public var position: SIMD3<Float> {
        let translation = transform.columns.3
        return SIMD3(translation.x, translation.y, translation.z)
    }
}
