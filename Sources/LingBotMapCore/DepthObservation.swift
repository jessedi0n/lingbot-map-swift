import simd

/// The model's prediction for one view of a window.
public struct DepthObservation: Sendable {
    /// RGBA pixels of the input view, `size.width` × `size.height`.
    public let rgb: [UInt8]
    public let size: FrameSize
    public var side: Int { size.width }
    /// Depth along the camera axis in the model's relative units.
    public let depth: [Float]
    public let confidence: [Float]
    /// Predicted camera position, in the same relative units as `depth`.
    public let translation: SIMD3<Float>
    public let rotation: simd_quatf
    /// Horizontal and vertical field of view in radians.
    public let fieldOfView: SIMD2<Float>

    public init(
        rgb: [UInt8], side: Int, depth: [Float], confidence: [Float],
        translation: SIMD3<Float>, rotation: simd_quatf, fieldOfView: SIMD2<Float>
    ) {
        self.init(rgb: rgb, size: FrameSize(square: side), depth: depth, confidence: confidence,
                  translation: translation, rotation: rotation, fieldOfView: fieldOfView)
    }

    public init(
        rgb: [UInt8], size: FrameSize, depth: [Float], confidence: [Float],
        translation: SIMD3<Float>, rotation: simd_quatf, fieldOfView: SIMD2<Float>
    ) {
        self.rgb = rgb
        self.size = size
        self.depth = depth
        self.confidence = confidence
        self.translation = translation
        self.rotation = rotation
        self.fieldOfView = fieldOfView
    }
}
