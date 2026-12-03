import CoreVideo
import Testing
@testable import LingBotMapCapture
import LingBotMapCore

// The frame helpers take `CVReadOnlyPixelBuffer`, which needs iOS 26 or macOS 26.
// These tests still build on older systems, so they return early when it is absent.

struct FrameBrightnessTests {
    private static let full = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
    private static let video = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange

    @Test func fullRangeBlack() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.full) { _, _ in 0 } == true)
    }
    @Test func videoRangeBlack() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.video) { _, _ in 16 } == true)
    }
    @Test func nearBlackNoise() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.full) { x, y in (x + y).isMultiple(of: 2) ? 1 : 0 } == true)
    }

    /// Bright row padding must not make a black image look usable.
    @Test func blackWithBrightRowPadding() throws {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        let padded = try #require(makeBuffer(Self.full) { _, _ in 0 })
        #expect(padded.withUnsafeBuffer { CVPixelBufferGetBytesPerRowOfPlane($0, 0) } > testWidth)
        #expect(isBlack(Self.full) { x, _ in x < testWidth ? 0 : 255 } == true)
    }

    @Test func dimScene() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.full) { _, _ in 6 } == false)
    }
    @Test func dimVideoRangeScene() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.video) { _, _ in 22 } == false)
    }
    @Test func darkSceneWithSmallLight() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.full) { x, y in x < 80 && y < 60 ? 200 : 0 } == false)
    }
    @Test func brightScene() {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        #expect(isBlack(Self.full) { _, y in y < 240 ? 210 : 45 } == false)
    }

    @Test func unknownFormatIsNotJudged() throws {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        let bgra = try #require(makeBuffer(kCVPixelFormatType_32BGRA) { _, _ in 0 })
        #expect(FrameBrightness(bgra) == nil)
    }

    private func isBlack(_ format: OSType, luma: (Int, Int) -> UInt8) -> Bool? {
        guard #available(iOS 26.0, macOS 26.0, *) else { return nil }
        return makeBuffer(format, luma: luma).flatMap(FrameBrightness.init)?.isNearlyBlack
    }
}

struct FrameSamplerTests {
    @Test func readsUprightFrame() async throws {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        let frame = try #require(makeBuffer(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) { _, y in y < 240 ? 210 : 45 })
        let pixels = try await FrameSampler().sample(frame)
        #expect(pixels.count == ModelInput.previewSide * ModelInput.previewSide * 4)
        #expect(pixels[0] == 210 && pixels[pixels.count - 4] == 45)
    }

    @Test func rotatesPortraitFramesClockwise() async throws {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        let frame = try #require(makeBuffer(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) { _, y in y < 240 ? 210 : 45 })
        let pixels = try await FrameSampler().sample(frame, orientation: .clockwise)
        #expect(pixels[0] == 45 && pixels[(ModelInput.previewSide - 1) * 4] == 210)
    }

    @Test func samplesDetailSize() async throws {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        let frame = try #require(makeBuffer(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) { _, _ in 128 })
        let pixels = try await FrameSampler().sample(frame, side: ModelInput.detailSide)
        #expect(pixels.count == ModelInput.detailSide * ModelInput.detailSide * 4)
    }

    @Test func samplesDepthCenterCroppedRotatedAndMasked() async throws {
        guard #available(iOS 26.0, macOS 26.0, *) else { return }
        let width = 8, height = 4 // side = 4, cropX = 2, cropY = 0
        let depthBuffer = try #require(makeDepthBuffer(width: width, height: height))
        let confBuffer = try #require(makeConfidenceBuffer(width: width, height: height))

        let sampled = try await FrameSampler().sampleDepth(
            depthBuffer,
            confidence: confBuffer,
            orientation: .clockwise,
            side: 4,
            minimumConfidence: 1
        )
        #expect(sampled.count == 16)
        // Sensor (2, 0) is crop (0, 0) -> clockwise lands at (3, 0), value = 0*8 + 2 + 1 = 3.
        #expect(sampled[0 * 4 + 3] == 3)
        // Sensor (3, 0) is crop (1, 0) -> clockwise lands at (3, 1), masked out by low confidence.
        #expect(sampled[1 * 4 + 3] == 0)
        // Sensor (4, 1) is crop (2, 1) -> clockwise lands at (2, 2), masked out by NaN.
        #expect(sampled[2 * 4 + 2] == 0)
        // Sensor (5, 3) is crop (3, 3) -> clockwise lands at (0, 3), value = 3*8 + 5 + 1 = 30.
        #expect(sampled[3 * 4 + 0] == 30)
    }
}

struct BlackFrameMonitorTests {
    @Test func debouncesBlackAndRecovery() {
        var monitor = BlackFrameMonitor()
        monitor.observe(isBlack: true, at: 0)
        #expect(monitor.state == .checking, "Startup black is withheld")
        monitor.observe(isBlack: true, at: 1)
        #expect(monitor.state == .black, "Persistent black is reported")
        monitor.observe(isBlack: false, at: 1.1)
        monitor.observe(isBlack: false, at: 1.2)
        #expect(monitor.state == .black, "Recovery is debounced")
        monitor.observe(isBlack: false, at: 1.3)
        #expect(monitor.state == .usable, "The camera recovers automatically")
        monitor.observe(isBlack: true, at: 1.4)
        monitor.observe(isBlack: true, at: 2)
        #expect(monitor.state == .usable, "A brief black keeps the scan running")
        monitor.observe(isBlack: true, at: 2.5)
        #expect(monitor.state == .black, "Black mid-scan pauses it")
    }

    @Test func clockSkipsGaps() {
        var clock = RecordingClock()
        _ = clock.advance(to: 100)
        _ = clock.advance(to: 101)
        clock.markGap()
        _ = clock.advance(to: 161)
        #expect(abs(clock.duration - 1 - 1.0 / 30) < 0.0001)
    }

    @Test func displayP3ConvertsToSRGB() {
        // Neutrals stay neutral under D65 P3 -> sRGB.
        let gray = FrameSampler.displayP3ToSRGB(r: 128, g: 128, b: 128)
        #expect(abs(Int(gray.0) - 128) <= 1 && abs(Int(gray.1) - 128) <= 1 && abs(Int(gray.2) - 128) <= 1)
        // Saturated P3 green boosts green relative to red when mapped into sRGB.
        let p3Green = FrameSampler.displayP3ToSRGB(r: 80, g: 220, b: 80)
        #expect(p3Green.1 > 220 && p3Green.0 < 80)
    }

    @Test func sharpnessGateSkipsBriefBlurWithoutStalling() {
        // Sharp checkerboard vs flat/blurred luma buffer.
        let width = 128, height = 128
        var sharp = [UInt8](repeating: 0, count: width * height)
        var blurred = [UInt8](repeating: 128, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                sharp[y * width + x] = ((x / 4 + y / 4) % 2 == 0) ? 220 : 40
                blurred[y * width + x] = UInt8(126 + ((x + y) % 5))
            }
        }
        let sharpScore = sharp.withUnsafeBufferPointer {
            FrameSharpness.measureLuma($0.baseAddress!, width: width, height: height, bytesPerRow: width)
        }
        let blurScore = blurred.withUnsafeBufferPointer {
            FrameSharpness.measureLuma($0.baseAddress!, width: width, height: height, bytesPerRow: width)
        }
        #expect(sharpScore > blurScore * 10)

        var gate = SharpnessGate()
        for _ in 0..<5 { gate.observe(sharpScore) }
        let acceptedSharp = gate.shouldAccept(sharpScore, at: 1.0)
        #expect(acceptedSharp)
        // Sudden blur is skipped briefly...
        let acceptedBlur1 = gate.shouldAccept(blurScore, at: 1.5)
        let acceptedBlur2 = gate.shouldAccept(blurScore, at: 1.6)
        #expect(!acceptedBlur1)
        #expect(!acceptedBlur2)
        // ...but never stalls past maxWait (0.25 s).
        let acceptedAfterTimeout = gate.shouldAccept(blurScore, at: 1.8)
        #expect(acceptedAfterTimeout)
    }
}

/// A width that isn't aligned gives the rows padding.
private let testWidth = 642

@available(iOS 26.0, macOS 26.0, *)
private func makeBuffer(_ format: OSType, luma: (Int, Int) -> UInt8) -> CVReadOnlyPixelBuffer? {
    let height = 480
    var attributes = CVPixelBufferCreationAttributes(
        pixelFormatType: CVPixelFormatType(rawValue: format), size: CVImageSize(width: testWidth, height: height)
    )
    attributes.backing = .ioSurface
    guard var pixels = try? CVMutablePixelBuffer(attributes) else { return nil }
    if format != kCVPixelFormatType_32BGRA {
        pixels.accessUnsafeMutableRawPlaneBytes { planes in
            for (index, plane) in planes.enumerated() {
                let bytes = plane.bytes
                let stride = bytes.count / height
                for offset in bytes.indices {
                    bytes[offset] = index == 0 ? luma(offset % stride, offset / stride) : 128
                }
            }
        }
    }
    return CVReadOnlyPixelBuffer(pixels)
}

@available(iOS 26.0, macOS 26.0, *)
private func makeDepthBuffer(width: Int, height: Int) -> CVReadOnlyPixelBuffer? {
    var buffer: CVPixelBuffer?
    guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_DepthFloat32, nil, &buffer) == kCVReturnSuccess,
          let depth = buffer else { return nil }
    guard CVPixelBufferLockBaseAddress(depth, []) == kCVReturnSuccess else { return nil }
    if let base = CVPixelBufferGetBaseAddress(depth) {
        let stride = CVPixelBufferGetBytesPerRow(depth)
        for y in 0..<height {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: Float.self)
            for x in 0..<width { row[x] = Float(y * width + x + 1) }
        }
        base.advanced(by: stride).assumingMemoryBound(to: Float.self)[4] = .nan
    }
    CVPixelBufferUnlockBaseAddress(depth, [])
    return CVReadOnlyPixelBuffer(unsafeBuffer: depth)
}

@available(iOS 26.0, macOS 26.0, *)
private func makeConfidenceBuffer(width: Int, height: Int) -> CVReadOnlyPixelBuffer? {
    var buffer: CVPixelBuffer?
    guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_OneComponent8, nil, &buffer) == kCVReturnSuccess,
          let conf = buffer else { return nil }
    guard CVPixelBufferLockBaseAddress(conf, []) == kCVReturnSuccess else { return nil }
    if let base = CVPixelBufferGetBaseAddress(conf) {
        let stride = CVPixelBufferGetBytesPerRow(conf)
        for y in 0..<height {
            let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
            for x in 0..<width { row[x] = 2 }
        }
        base.assumingMemoryBound(to: UInt8.self)[3] = 0
    }
    CVPixelBufferUnlockBaseAddress(conf, [])
    return CVReadOnlyPixelBuffer(unsafeBuffer: conf)
}
