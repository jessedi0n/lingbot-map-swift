import CoreVideo

@available(iOS 26.0, macOS 26.0, *)
public struct VideoFrame: Sendable {
    public let buffer: CVReadOnlyPixelBuffer
    /// Seconds since the recording started.
    public let timestamp: Double

    public init(buffer: CVReadOnlyPixelBuffer, timestamp: Double) {
        self.buffer = buffer
        self.timestamp = timestamp
    }
}
