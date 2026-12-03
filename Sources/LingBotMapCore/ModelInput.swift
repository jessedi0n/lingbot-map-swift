/// Input sizes of the bundled Core ML models.
public enum ModelInput {
    /// Square input side of the live preview pass, in pixels.
    public static let previewSide = 224
    /// Square input side of the final pass. Depth error is about a third of the preview's.
    public static let detailSide = 392
    public static let previewSize = FrameSize(square: previewSide)
    public static let detailSize = FrameSize(square: detailSide)
    /// Number of views the model reconstructs together.
    public static let framesPerWindow = 3
}
