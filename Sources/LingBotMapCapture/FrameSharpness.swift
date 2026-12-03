import CoreVideo
import Foundation

/// Measures relative image sharpness (normalized Laplacian variance) on a camera frame
/// so the capture loop can skip motion-blurred frames without stalling on plain surfaces.
public struct FrameSharpness: Sendable {
    /// Illumination-normalized Laplacian variance (higher means crisper edges).
    public let score: Float

    /// Samples a sparse grid of the luma plane in < 0.2 ms. Returns `nil` for unsupported formats.
    @available(iOS 26.0, macOS 26.0, *)
    public init?(_ buffer: CVReadOnlyPixelBuffer) {
        let value: Float? = buffer.withUnsafeBuffer { pixelBuffer in
            let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
            guard format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                    || format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange else {
                return nil
            }
            guard CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else { return nil }
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            let width = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
            let height = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
            let stride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
            guard width >= 32, height >= 32,
                  let base = CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0)?.assumingMemoryBound(to: UInt8.self) else {
                return nil
            }
            return Self.measureLuma(base, width: width, height: height, bytesPerRow: stride)
        }
        guard let value else { return nil }
        self.score = value
    }

    /// Computes normalized Laplacian variance on a 1-channel luma buffer.
    public static func measureLuma(
        _ luma: UnsafePointer<UInt8>, width: Int, height: Int, bytesPerRow: Int
    ) -> Float {
        let stepX = max(width / 48, 2)
        let stepY = max(height / 48, 2)
        let marginX = max(width / 8, 2)
        let marginY = max(height / 8, 2)
        var sumLuma: Double = 0
        var sumLap: Double = 0
        var sumLap2: Double = 0
        var count = 0

        var y = marginY
        while y < height - marginY {
            let row = y * bytesPerRow
            let above = (y - 2) * bytesPerRow
            let below = (y + 2) * bytesPerRow
            var x = marginX
            while x < width - marginX {
                let c = Double(luma[row + x])
                let lap = 4 * c - Double(luma[row + x - 2]) - Double(luma[row + x + 2])
                    - Double(luma[above + x]) - Double(luma[below + x])
                sumLuma += c
                sumLap += lap
                sumLap2 += lap * lap
                count += 1
                x += stepX
            }
            y += stepY
        }
        guard count > 0 else { return 0 }
        let n = Double(count)
        let meanLuma = sumLuma / n
        let meanLap = sumLap / n
        let variance = max(0, sumLap2 / n - meanLap * meanLap)
        let norm = (meanLuma + 16) * (meanLuma + 16)
        return Float(variance / norm)
    }
}

/// Tracks recent frame sharpness so the capture loop can briefly wait out motion blur
/// without ever stalling on low-texture walls.
public struct SharpnessGate: Sendable {
    private var recentPeak: Float = 0
    private var waitStart: Double?

    public init() {}

    public mutating func reset() {
        recentPeak = 0
        waitStart = nil
    }

    /// Records the sharpness of a camera frame.
    public mutating func observe(_ score: Float) {
        guard score.isFinite, score >= 0 else { return }
        // Fast attack, slow decay tracks the scene's typical sharp level.
        if score >= recentPeak {
            recentPeak = recentPeak == 0 ? score : (0.7 * recentPeak + 0.3 * score)
        } else {
            recentPeak = 0.96 * recentPeak + 0.04 * score
        }
    }

    /// Returns `true` when `score` is sharp enough to accept, or when we have waited long enough
    /// (`maxWait` seconds) so plain surfaces never stall capture.
    public mutating func shouldAccept(_ score: Float, at timestamp: Double, maxWait: Double = 0.25) -> Bool {
        guard recentPeak > 0.002 else {
            waitStart = nil
            return true
        }
        if score >= recentPeak * 0.55 {
            waitStart = nil
            return true
        }
        if let start = waitStart {
            if timestamp - start >= maxWait {
                waitStart = nil
                return true
            }
            return false
        }
        waitStart = timestamp
        return false
    }
}
