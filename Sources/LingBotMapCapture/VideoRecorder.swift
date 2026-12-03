import AVFoundation
import CoreVideo
import Foundation

/// Writes camera frames to a temporary H.264 movie.
public struct VideoRecorder: Sendable {
    public init() {}

    /// `rotation` is the clockwise angle in degrees that turns the frames upright.
    /// Returns nil when fewer than two frames arrive.
    @available(iOS 26.0, macOS 26.0, *)
    @concurrent
    public func record(_ frames: AsyncStream<VideoFrame>, rotation: Double) async throws -> URL? {
        var incoming = frames.makeAsyncIterator()
        guard let first = await incoming.next() else { return nil }
        try Task.checkCancellation()

        let output = URL.temporaryDirectory.appending(path: "Scan-\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: output, fileType: .mov)
        var keepFile = false
        defer {
            if !keepFile {
                if writer.status == .writing { writer.cancelWriting() }
                try? FileManager.default.removeItem(at: output)
            }
        }

        let dimensions = first.buffer.withUnsafeBuffer { buffer in
            (width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: dimensions.width,
            AVVideoHeightKey: dimensions.height
        ])
        input.expectsMediaDataInRealTime = true
        input.transform = CGAffineTransform(rotationAngle: rotation * .pi / 180)
        guard writer.canAdd(input) else { throw CocoaError(.fileWriteUnknown) }
        let receiver = writer.inputPixelBufferReceiver(for: input, pixelBufferAttributes: nil)
        try writer.start()
        writer.startSession(atSourceTime: .zero)
        var appended = 0

        if try receiver.appendImmediately(first.buffer, with: .zero) { appended += 1 }
        while let frame = await incoming.next() {
            try Task.checkCancellation()
            let time = CMTime(seconds: frame.timestamp - first.timestamp, preferredTimescale: 60_000)
            if try receiver.appendImmediately(frame.buffer, with: time) { appended += 1 }
        }
        try Task.checkCancellation()
        guard appended > 1 else { return nil }
        receiver.finish()
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
        try Task.checkCancellation()
        keepFile = true
        return output
    }
}
