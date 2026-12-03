import simd

/// The model's prediction for one view of a window.
public struct DepthObservation: Sendable {
    /// RGBA pixels of the input view, `side` × `side`.
    public let rgb: [UInt8]
    public let side: Int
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
        self.rgb = rgb
        self.side = side
        self.depth = depth
        self.confidence = confidence
        self.translation = translation
        self.rotation = rotation
        self.fieldOfView = fieldOfView
    }
}
