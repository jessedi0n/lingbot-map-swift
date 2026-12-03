#if DEBUG
import AVFoundation
import LingBotMapCapture
import LingBotMapCore
import simd

/// Replays three views of the LingBot-Map courthouse example with fixed camera poses.
/// Launch a Debug build with `--sample-scan` to exercise inference and fusion without
/// a camera, and add `--long` for a 36-view memory and thermal check.
enum SampleScan {
    static var isRequested: Bool { ProcessInfo.processInfo.arguments.contains("--sample-scan") }
    static var shouldPrepare: Bool { ProcessInfo.processInfo.arguments.contains("--prepare") }

    static func frames(previewSize: FrameSize, detailSize: FrameSize) async throws -> (preview: [ScanFrame], detail: [ScanFrame]) {
        if let file = UserDefaults.standard.string(forKey: "replayFile") {
            let url = URL.documentsDirectory.appending(path: file)
            let recording = try ScanRecording(data: Data(contentsOf: url))
            return try (
                FrameSampler.replayFrames(recording.preview, alternate: recording.detail, size: previewSize),
                FrameSampler.replayFrames(recording.detail, alternate: recording.preview, size: detailSize)
            )
        }
        guard let url = Bundle.main.url(forResource: "SampleScan", withExtension: "mp4") else {
            throw ReconstructionError.invalidFrame
        }
        async let previewImages = sample(url, maxSize: max(previewSize.width, previewSize.height))
        async let detailImages = sample(url, maxSize: max(detailSize.width, detailSize.height))
        // Position, rotation quaternion, and field of view of each source view.
        let calibration: [(SIMD3<Float>, SIMD4<Float>, SIMD2<Float>)] = [
            (SIMD3(0, 0, 0.0075), SIMD4(0, 0.0011, 0.0003, 0.9901), SIMD2(1.3664, 0.6610)),
            (SIMD3(0.4943, -0.0259, 0.0792), SIMD4(0.0363, -0.2111, 0.0357, 0.9609), SIMD2(1.3053, 0.6280)),
            (SIMD3(0.8450, 0.0303, 0.4714), SIMD4(-0.0176, -0.3584, 0.0392, 0.9107), SIMD2(1.2401, 0.5857))
        ]
        let order = ProcessInfo.processInfo.arguments.contains("--long")
            ? (0..<36).map { [0, 1, 2, 1][$0 % 4] }
            : [0, 1, 2, 1, 0]
        func frames(_ images: [CGImage], size: FrameSize) throws -> [ScanFrame] {
            let inputs = try images.enumerated().map { index, image in
                let (position, quaternion, fieldOfView) = calibration[index]
                var transform = simd_float4x4(simd_quatf(vector: quaternion).normalized)
                transform.columns.3 = SIMD4(position, 1)
                let source = SIMD2(Float(image.width), Float(image.height))
                // The original sample calibration describes the 224 px center crop.
                let center = Float(ModelInput.previewSide) / 2
                let focal = SIMD2(center / tan(fieldOfView.x / 2), center / tan(fieldOfView.y / 2))
                let scale = min(source.x, source.y) / Float(ModelInput.previewSide)
                let principal = source / 2 + 0.5 * (scale - 1)
                let intrinsics = size.croppingIntrinsics(
                    SIMD4(focal.x * scale, focal.y * scale, principal.x, principal.y), from: source
                )
                return (try FrameSampler.pixels(from: image, size: size), transform, intrinsics)
            }
            return order.enumerated().map { index, source in
                let (rgb, transform, intrinsics) = inputs[source]
                return ScanFrame(id: index, rgb: rgb, size: size, transform: transform, intrinsics: intrinsics)
            }
        }
        let (preview, detail) = try await (previewImages, detailImages)
        return try (frames(preview, size: previewSize), frames(detail, size: detailSize))
    }

    private static func sample(_ url: URL, maxSize: Int) async throws -> [CGImage] {
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration).seconds
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: maxSize * 4, height: maxSize * 4)
        generator.requestedTimeToleranceBefore = CMTime(seconds: 0.04, preferredTimescale: 600)
        generator.requestedTimeToleranceAfter = CMTime(seconds: 0.04, preferredTimescale: 600)
        var frames: [CGImage] = []
        for index in 0..<3 {
            let time = CMTime(seconds: duration * (Double(index) + 0.5) / 3, preferredTimescale: 600)
            frames.append(try await generator.image(at: time).image)
        }
        return frames
    }
}
#endif
