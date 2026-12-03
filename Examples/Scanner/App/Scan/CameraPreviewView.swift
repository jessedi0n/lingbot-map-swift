import AVFoundation
import OSLog
import UIKit

@MainActor
final class CameraPreviewView: UIView {
    private let video = AVSampleBufferDisplayLayer()
    private let synchronizer = AVSampleBufferRenderSynchronizer()
    private let logger = Logger(subsystem: "LingBotScanner", category: "camera-preview")
    private var lastError: String?
    private var rotation: CGFloat = 90

    var isDisplayingVideo: Bool { video.isReadyForDisplay }

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .black
        clipsToBounds = true
        isAccessibilityElement = true
        accessibilityLabel = String(localized: "Live rear camera")
        video.videoGravity = .resizeAspectFill
        layer.addSublayer(video)
        synchronizer.addRenderer(video.sampleBufferRenderer)
        synchronizer.delaysRateChangeUntilHasSufficientMediaData = false
        synchronizer.setRate(1, time: .zero)
    }

    convenience init() { self.init(frame: .zero) }

    @available(*, unavailable)
    required init?(coder: NSCoder) { nil }

    override func layoutSubviews() {
        super.layoutSubviews()
        let sideways = abs(sin(rotation * .pi / 180)) > 0.5
        let size = sideways ? CGSize(width: bounds.height, height: bounds.width) : bounds.size
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        video.bounds = CGRect(origin: .zero, size: size)
        video.position = CGPoint(x: bounds.midX, y: bounds.midY)
        video.setAffineTransform(CGAffineTransform(rotationAngle: rotation * .pi / 180))
        CATransaction.commit()
    }

    func present(_ image: CVReadOnlyPixelBuffer, timestamp: Double, rotation: CGFloat) {
        if self.rotation != rotation {
            self.rotation = rotation
            setNeedsLayout()
        }

        var sample = CMReadySampleBuffer(
            pixelBuffer: image, presentationTimeStamp: CMTime(seconds: timestamp, preferredTimescale: 60_000)
        )
        sample.sampleAttachments.displayImmediately = true
        let renderer = video.sampleBufferRenderer
        // The ready-buffer wrapper converts to the CMSampleBuffer the renderer takes.
        CMReadySampleBuffer<CMSampleBuffer.DynamicContent>(sample).withUnsafeSampleBuffer { buffer in
            renderer.enqueue(buffer)
        }
        if renderer.status == .failed, let error = renderer.error {
            report(error)
            renderer.flush()
        } else {
            lastError = nil
        }
    }

    private func report(_ error: any Error) {
        let message = error.localizedDescription
        guard message != lastError else { return }
        lastError = message
        logger.error("Camera preview enqueue failed: \(message, privacy: .public)")
    }
}
