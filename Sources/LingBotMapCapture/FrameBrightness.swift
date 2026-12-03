import CoreVideo

/// Luma statistics from a sparse grid, normalized to 0...255.
@available(iOS 26.0, macOS 26.0, *)
public struct FrameBrightness: Sendable {
    public let mean: Float
    public let brightFraction: Float

    /// Requiring both conditions keeps dim scenes and small bright details usable.
    public var isNearlyBlack: Bool { mean < 2 && brightFraction < 0.005 }

    /// Returns nil for formats that cannot be judged. Callers treat those as usable.
    public init?(_ image: CVReadOnlyPixelBuffer) {
        guard let light = image.withUnsafeBuffer({ Self.measure($0) }) else { return nil }
        mean = light.mean
        brightFraction = light.bright
    }

    private static func measure(_ buffer: CVPixelBuffer) -> (mean: Float, bright: Float)? {
        let videoRange: Bool
        switch CVPixelBufferGetPixelFormatType(buffer) {
        case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange: videoRange = false
        case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: videoRange = true
        default: return nil
        }
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
        guard width > 0, height > 0,
              let luma = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)?.assumingMemoryBound(to: UInt8.self) else {
            return nil
        }

        let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let columns = 40
        let rows = 30
        var total: Float = 0
        var bright = 0
        for row in 0..<rows {
            let line = luma + (2 * row + 1) * height / (2 * rows) * stride
            for column in 0..<columns {
                let raw = Float(line[(2 * column + 1) * width / (2 * columns)])
                let value = videoRange ? min(max((raw - 16) * 255 / 219, 0), 255) : raw
                total += value
                if value > 12 { bright += 1 }
            }
        }
        let count = Float(rows * columns)
        return (total / count, Float(bright) / count)
    }
}
