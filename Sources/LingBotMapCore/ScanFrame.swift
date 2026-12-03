import simd

/// One camera view prepared for the model, with its tracked pose.
public struct ScanFrame: Identifiable, Sendable {
    public let id: Int
    /// RGBA pixels, `size.width` × `size.height`.
    public let rgb: [UInt8]
    public let size: FrameSize
    public var side: Int { size.width }
    /// Camera to scene, for an image camera with X right, Y down, and Z forward.
    public let transform: simd_float4x4
    /// fx, fy, cx, cy in pixels of the input image.
    public let intrinsics: SIMD4<Float>

    public init(id: Int, rgb: [UInt8], side: Int = ModelInput.previewSide, transform: simd_float4x4, intrinsics: SIMD4<Float>) {
        self.init(id: id, rgb: rgb, size: FrameSize(square: side), transform: transform, intrinsics: intrinsics)
    }

    public init(id: Int, rgb: [UInt8], size: FrameSize, transform: simd_float4x4, intrinsics: SIMD4<Float>) {
        self.id = id
        self.rgb = rgb
        self.size = size
        self.transform = transform
        self.intrinsics = intrinsics
    }

    /// The same view with aspect-filled pixels at another input size.
    public func resized(rgb: [UInt8], side target: Int) -> Self {
        resized(rgb: rgb, size: FrameSize(square: target))
    }

    public func resized(rgb: [UInt8], size target: FrameSize) -> Self {
        Self(id: id, rgb: rgb, size: target, transform: transform,
             intrinsics: target.croppingIntrinsics(intrinsics, from: SIMD2(Float(size.width), Float(size.height))))
    }

    public var position: SIMD3<Float> {
        let translation = transform.columns.3
        return SIMD3(translation.x, translation.y, translation.z)
    }
}
