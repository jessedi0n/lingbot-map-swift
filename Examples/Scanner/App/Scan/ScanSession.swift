import ARKit
import AVFoundation
import LingBotMapCapture
import LingBotMapCore
import LingBotMapInference
import Observation
import OSLog
import UIKit
import simd

/// Runs one camera scan: ARKit tracking, view selection, live preview windows,
/// and the high-detail final pass.
@MainActor
@Observable
final class ScanSession {
    enum Phase {
        case ready
        case previewing
        case recording
        case finishing
        case result
    }

    /// Limits that keep a scan within the iPhone's memory and thermal budget.
    enum Limits {
        static let duration: Double = 180
        static let views = 120
        /// Minimum time between accepted views, in seconds.
        static let viewInterval: Double = 0.33
        /// Minimum camera travel between views, in meters, when facing the same way or turning.
        static let spacing: (straight: Float, turning: Float) = (0.07, 0.13)
        /// Stop accepting new views if free memory drops below this floor, in bytes.
        static let minimumFreeMemory = 500 * 1_048_576
        /// Delay before showing ARKit's sparse placeholder cloud so warm scans go straight to the real mesh.
        static let placeholderDelay: Duration = .seconds(2)
    }

    var phase: Phase = .ready {
        didSet {
            // Auto-lock would stop the camera and the GPU work of the final pass.
            UIApplication.shared.isIdleTimerDisabled = phase == .previewing || phase == .recording || phase == .finishing
        }
    }
    // The feature extensions share mutation of scan state on the main actor.
    var cloud: PointCloud?
    /// Instant rough preview from ARKit feature points shown until LingBot's first window arrives.
    var fastCloud: PointCloud?
    /// The fused surface: live during the scan, then the detailed one.
    var mesh: Mesh?
    /// Final textured mesh with packed RGBA atlas for the Metal viewer and USDZ export.
    var texturedMesh: TexturedMesh?
    /// Final 3D Gaussian splats for the photographic result view and `.splat` export.
    var splats: GaussianSplatCloud?
    var viewCount = 0
    var mappedViewCount = 0
    var hint = CaptureHint.findingPosition
    var isPreviewVisible = false
    var hasCameraFrame = false
    /// True after the camera delivers an image with visible content.
    var hasUsableFrame = false
    var cameraIssue: CameraIssue?
    private(set) var needsCameraPermission = false
    var isReconstructing = false
    /// True once live inference models are loaded and warmed up for immediate scanning.
    var isEngineReady = false
    /// True once ARKit camera tracking is `.normal`.
    var isTrackingReady = false
    /// Progress of the high-detail pass, from 0 to 1, while it runs.
    var detailProgress: Double?
    var error: String?
    var videoURL: URL?
    var pointCloudURL: URL?
    var meshURL: URL?
    /// Self-contained textured USDZ archive for AR Quick Look and 3D tools.
    var usdzURL: URL?
    /// 3D Gaussian splats in the antimatter15 `.splat` format for WebGL viewers and SuperSplat.
    var splatURL: URL?
    /// The model inputs of the scan, for replaying it with `lingbot-replay`.
    var recordingURL: URL?
    /// Offline LiDAR ground-truth depth sidecar (`.depth`) for `lingbot-replay` evaluation in Debug builds.
    var groundTruthURL: URL?
    #if DEBUG
    /// True on LiDAR-equipped devices where offline ground-truth depth capture is available.
    static var supportsGroundTruthDepth: Bool {
        ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }
    /// Opt-in Debug setting to record an offline `.depth` ground-truth sidecar alongside `.lingbotscan`.
    /// Reconstruction stays strictly camera-only; LiDAR is never fed to the model or fusion.
    var recordGroundTruth: Bool = UserDefaults.standard.bool(forKey: "recordGroundTruth") {
        didSet { UserDefaults.standard.set(recordGroundTruth, forKey: "recordGroundTruth") }
    }
    /// True while the active scan is recording an offline LiDAR ground-truth sidecar.
    private(set) var isCapturingGroundTruth = false
    #endif

    private var canScan: Bool { ARWorldTrackingConfiguration.isSupported }
    var hasPendingWindows: Bool { windows.pendingCount > 0 || streamQueue.pendingCount > 0 }

    @ObservationIgnored var library: ScanLibrary?
    @ObservationIgnored let session = ARSession()
    @ObservationIgnored var engine = ReconstructionEngine(models: LaunchOptions.models, computeUnits: LaunchOptions.computeUnits)
    @ObservationIgnored var streamingEngine: StreamingReconstructionEngine? = {
        let location = LaunchOptions.streamingModels
        guard StreamingReconstructionEngine.isAvailable(at: location) else { return nil }
        return StreamingReconstructionEngine(models: location, computeUnits: LaunchOptions.computeUnits)
    }()
    @ObservationIgnored var captureSizes: (preview: FrameSize, detail: FrameSize)?

    func modelInputSizes() async throws -> (preview: FrameSize, detail: FrameSize) {
        let preview = if let streamingEngine {
            try await streamingEngine.inputSize()
        } else {
            try await engine.previewSize()
        }
        return (preview, try await engine.detailSize())
    }

    @ObservationIgnored let sampler = FrameSampler()
    @ObservationIgnored let logger = Logger(subsystem: "LingBotScanner", category: "scan")
    @ObservationIgnored var events: ARSessionEvents?
    @ObservationIgnored weak var preview: CameraPreviewView?
    @ObservationIgnored var scanID = UUID()

    // Tasks owned by the current scan.
    @ObservationIgnored var watchdog: Task<Void, Never>?
    @ObservationIgnored var sampling: Task<Void, Never>?
    @ObservationIgnored var reconstruction: Task<Void, Never>?
    @ObservationIgnored var liveFusion: Task<Void, Never>?
    @ObservationIgnored var preloading: Task<Void, Never>?
    @ObservationIgnored var modelCleanup: Task<Void, Never>?
    @ObservationIgnored var videoRecording: Task<Void, Never>?
    @ObservationIgnored var videoFrames: AsyncStream<VideoFrame>.Continuation?

    // Reconstruction state.
    @ObservationIgnored var fusion = ScanFusion()
    @ObservationIgnored var windows = FrameWindows()
    @ObservationIgnored var streamQueue = StreamingQueue()
    @ObservationIgnored var streamFrames: [ScanFrame] = []
    @ObservationIgnored var streamObservations: [DepthObservation] = []
    /// Every accepted view at the final pass's input size.
    @ObservationIgnored var detailFrames: [ScanFrame] = []
    /// Compressed 1024 px HEIC keyframes used for high-resolution texture-atlas baking.
    @ObservationIgnored var keyframes: [KeyframeImage] = []
    /// Detail views of a sample scan, held back until its preview windows finish.
    @ObservationIgnored var pendingDetail: [ScanFrame] = []
    @ObservationIgnored var recording = ScanRecording(preview: [], detail: [])
    #if DEBUG
    @ObservationIgnored var groundTruthDepth = GroundTruthDepth()
    #endif
    @ObservationIgnored var reconstructionFailed = false

    // Camera state.
    @ObservationIgnored var mapper = SceneMapper()
    @ObservationIgnored var featurePreview = FeaturePointPreview()
    @ObservationIgnored var lastFastPreviewTimestamp = -Double.infinity
    @ObservationIgnored var lastAcceptedTransform: simd_float4x4?
    @ObservationIgnored var lastAcceptedTimestamp = -Double.infinity
    @ObservationIgnored var lastCameraTimestamp = -Double.infinity
    @ObservationIgnored var lastCameraArrival: ContinuousClock.Instant?
    @ObservationIgnored var recordingStartedAt: ContinuousClock.Instant?
    @ObservationIgnored var lastVideoTimestamp = -Double.infinity
    @ObservationIgnored var isInterrupted = false
    @ObservationIgnored var blackFrames = BlackFrameMonitor()
    @ObservationIgnored var sharpnessGate = SharpnessGate()
    @ObservationIgnored var clock = RecordingClock()

    // MARK: - Lifecycle

    func start() {
        guard phase == .ready || phase == .result else { return }
        reset(releaseModels: false)
        guard canScan else {
            error = ScanSessionError.unsupported.localizedDescription
            return
        }
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        guard status != .denied, status != .restricted else {
            failForCameraPermission()
            return
        }
        // The view mounts the camera preview, then calls runCamera(). Starting
        // ARKit shows the permission prompt when access is undecided and warms
        // up tracking + Core ML models before the user taps Start Scanning.
        #if DEBUG
        isCapturingGroundTruth = recordGroundTruth && Self.supportsGroundTruthDepth
        #endif
        phase = .previewing
    }

    /// Transitions from the live viewfinder into active scanning without resetting ARKit tracking
    /// or cancelling in-flight model warm-up.
    func beginRecording() {
        guard phase == .previewing else { return }
        mapper.reset()
        featurePreview.reset()
        fastCloud = nil
        lastFastPreviewTimestamp = -.infinity
        lastAcceptedTransform = nil
        lastAcceptedTimestamp = -.infinity
        lastVideoTimestamp = -.infinity
        sharpnessGate.reset()
        clock = RecordingClock()
        fusion = ScanFusion()
        windows = FrameWindows()
        streamQueue = StreamingQueue()
        streamFrames = []
        streamObservations = []
        detailFrames = []
        keyframes = []
        recording = ScanRecording(preview: [], detail: [])
        #if DEBUG
        groundTruthDepth = GroundTruthDepth()
        #endif
        reconstructionFailed = false
        recordingStartedAt = .now
        phase = .recording
        show(isTrackingReady ? .keepMoving : .findingPosition)
    }

    /// Switches to a reconstruction model bundle installed after launch, such as a downloaded archive.
    /// Automatically enables single-frame `MLState` streaming when `StreamingStages.json` is present.
    /// Takes effect only between scans.
    func useModels(_ location: ModelLocation) {
        guard phase == .ready, reconstruction == nil, preloading == nil else { return }
        engine = ReconstructionEngine(models: location, computeUnits: LaunchOptions.computeUnits)
        if StreamingReconstructionEngine.isAvailable(at: location) {
            streamingEngine = StreamingReconstructionEngine(models: location, computeUnits: LaunchOptions.computeUnits)
            logger.notice("Using downloaded LingBot-Map model (streaming + detail)")
        } else {
            logger.notice("Using downloaded reconstruction model")
        }
        isEngineReady = false
    }

    /// Enables single-frame `MLState` streaming live preview from a cached download pack between scans.
    func useStreamingModels(_ location: ModelLocation) {
        guard phase == .ready, reconstruction == nil, preloading == nil, streamingEngine == nil else { return }
        guard StreamingReconstructionEngine.isAvailable(at: location) else { return }
        streamingEngine = StreamingReconstructionEngine(models: location, computeUnits: LaunchOptions.computeUnits)
        isEngineReady = false
        logger.notice("Using downloaded streaming models")
    }

    /// Called when the app moves to the background so GPU/ARKit work stops cleanly.
    func handleBackground() {
        switch phase {
        case .recording:
            stop()
        case .previewing:
            reset(releaseModels: true)
        case .ready, .result:
            releaseModels()
        case .finishing:
            break
        }
    }

    /// Frees resident models when iOS signals memory pressure outside an active scan.
    func handleMemoryWarning() {
        guard phase == .ready || phase == .result else { return }
        releaseModels()
    }

    private func releaseModels() {
        preloading?.cancel()
        preloading = nil
        isEngineReady = false
        let previousCleanup = modelCleanup
        modelCleanup = Task { [engine, streamingEngine] in
            await previousCleanup?.value
            await engine.releaseModels()
            await streamingEngine?.releaseModels()
        }
    }

    func stopOrCancel() {
        if phase == .recording, hasUsableFrame { stop() } else { reset() }
    }

    func stop() {
        guard phase == .recording else { return }
        guard hasUsableFrame else {
            if cameraIssue == .black {
                fail(ScanSessionError.cameraBlack)
            } else if hasCameraFrame {
                fail(ScanSessionError.cameraStartup)
            } else {
                reset()
            }
            return
        }
        cameraIssue = nil
        watchdog?.cancel()
        watchdog = nil
        sampling?.cancel()
        sampling = nil
        session.pause()
        videoFrames?.finish()
        videoFrames = nil
        phase = .finishing
        schedule()
    }

    func reset() {
        reset(releaseModels: false)
    }

    func reset(releaseModels shouldRelease: Bool) {
        scanID = UUID()
        for task in [watchdog, sampling, reconstruction, liveFusion, preloading, videoRecording] { task?.cancel() }
        (watchdog, sampling, reconstruction, liveFusion, preloading, videoRecording) = (nil, nil, nil, nil, nil, nil)
        let previousCleanup = modelCleanup
        if shouldRelease {
            isEngineReady = false
            modelCleanup = Task { [engine, streamingEngine] in
                await previousCleanup?.value
                await engine.releaseModels()
                await streamingEngine?.releaseModels()
            }
        } else {
            modelCleanup = Task { [streamingEngine] in
                await previousCleanup?.value
                await streamingEngine?.reset()
            }
        }
        session.pause()
        session.delegate = nil
        events = nil
        videoFrames?.finish()
        videoFrames = nil
        let tempDir = URL.temporaryDirectory.standardizedFileURL.path(percentEncoded: false)
        let tempPrefix = tempDir.hasSuffix("/") ? tempDir : tempDir + "/"
        for url in [videoURL, pointCloudURL, meshURL, usdzURL, splatURL, recordingURL, groundTruthURL].compactMap(\.self)
            where url.standardizedFileURL.path(percentEncoded: false).hasPrefix(tempPrefix) {
            try? FileManager.default.removeItem(at: url)
        }
        (videoURL, pointCloudURL, meshURL, usdzURL, splatURL, recordingURL, groundTruthURL) = (nil, nil, nil, nil, nil, nil, nil)

        fusion = ScanFusion()
        windows = FrameWindows()
        streamQueue = StreamingQueue()
        streamFrames = []
        streamObservations = []
        detailFrames = []
        keyframes = []
        pendingDetail = []
        recording = ScanRecording(preview: [], detail: [])
        #if DEBUG
        groundTruthDepth = GroundTruthDepth()
        isCapturingGroundTruth = false
        #endif
        reconstructionFailed = false
        mapper.reset()
        featurePreview.reset()
        lastFastPreviewTimestamp = -.infinity
        lastAcceptedTransform = nil
        lastAcceptedTimestamp = -.infinity
        lastCameraTimestamp = -.infinity
        lastVideoTimestamp = -.infinity
        lastCameraArrival = nil
        recordingStartedAt = nil
        isInterrupted = false
        blackFrames = BlackFrameMonitor()
        sharpnessGate.reset()
        clock = RecordingClock()

        phase = .ready
        cloud = nil
        fastCloud = nil
        mesh = nil
        texturedMesh = nil
        splats = nil
        viewCount = 0
        mappedViewCount = 0
        hint = .findingPosition
        isPreviewVisible = false
        hasCameraFrame = false
        hasUsableFrame = false
        isTrackingReady = false
        cameraIssue = nil
        needsCameraPermission = false
        isReconstructing = false
        detailProgress = nil
        error = nil
    }

    // MARK: - Failures

    func failForCameraPermission() {
        fail(ScanSessionError.cameraDenied)
        needsCameraPermission = true
    }

    func fail(_ error: any Error) {
        let message = error.localizedDescription
        reset()
        self.error = message
    }

}
