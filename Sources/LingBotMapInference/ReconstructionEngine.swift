import CoreML
import Foundation
import LingBotMapCore
import OSLog
#if os(iOS)
import os
#endif
import simd

/// Runs the split LingBot-Map model with Core ML, one stage at a time.
public actor ReconstructionEngine {
    private static let channels = 2_048
    /// Left free for attention features, fusion, ARKit, and the renderer.
    private static let reservedMemory = 1_200 * 1_048_576
    /// Windows whose attention features may be in memory at once while windows are pipelined,
    /// and per call when stages cannot stay loaded.
    private static let windowsInFlight = 2
    private var loaded: [String: MLModel] = [:]
    private var loadedSize: FrameSize?
    private var cachedStages: [ModelStage]?
    private var cachedStreamingDefault: Bool?
    let models: ModelLocation
    let computeUnits: MLComputeUnits
    let pipelinesWindows: Bool
    let predictsCameraPose: Bool
    private let logger = Logger(subsystem: "LingBotMap", category: "inference")
    /// True once preview stages have been loaded and warmed up for inference.
    public private(set) var isPrepared = false
    /// Measurements of the most recent `observe` call.
    public private(set) var lastMetrics: InferenceMetrics?

    /// - Parameters:
    ///   - pipelinesWindows: When `true` (the default) and every stage fits in memory,
    ///     several windows overlap: one window's Neural Engine stages run while another window's GPU
    ///     stages run. Each window's results are identical to running the windows one after another.
    ///   - predictsCameraPose: When `false` (the default), skips loading and running the 110 MB
    ///     `CameraPose` head because tracked ARKit poses and triangulation supply camera geometry.
    public init(
        models: ModelLocation = .bundle(.main), computeUnits: MLComputeUnits = .cpuAndGPU,
        pipelinesWindows: Bool = true, predictsCameraPose: Bool = false
    ) {
        self.models = models
        self.computeUnits = computeUnits
        self.pipelinesWindows = pipelinesWindows
        self.predictsCameraPose = predictsCameraPose
    }

    /// Returns `true` when `ReconstructionStages.json` is present at `models`.
    public static func isAvailable(at models: ModelLocation) -> Bool {
        models.url("ReconstructionStages", extension: "json") != nil
    }

    /// Input dimensions of the batched preview function, or the standalone export.
    public func previewSize() throws -> FrameSize {
        let input = try loadStages()[0]
        if try hasStreamingDefault() { return input.detailSize ?? ModelInput.detailSize }
        return input.inputSize ?? ModelInput.previewSize
    }

    /// Input dimensions of the detail function, or the standalone export.
    public func detailSize() throws -> FrameSize {
        let input = try loadStages()[0]
        return input.detailSize ?? input.inputSize ?? ModelInput.detailSize
    }

    func functionName(for size: FrameSize) throws -> String? {
        let input = try loadStages()[0]
        if try hasStreamingDefault() { return "detail" }
        if input.inputSize != nil, size == input.inputSize { return nil }
        return size == (input.detailSize ?? ModelInput.detailSize) ? "detail" : nil
    }

    /// Whether the default function is the single-frame streaming entry point, so batched windows
    /// must use `detail`. Merged packs from before `streamingDefault` mark this only through the
    /// `functionName` of their `StreamingStages.json`.
    private func hasStreamingDefault() throws -> Bool {
        if let cachedStreamingDefault { return cachedStreamingDefault }
        let value = try loadStages()[0].streamingDefault
            ?? ((try? StreamingManifest.load(from: models))?.functionName != nil)
        cachedStreamingDefault = value
        return value
    }

    public func observe(
        windows: [[[UInt8]]], side: Int,
        progress: @Sendable (Int, Int) async -> Void = { _, _ in }
    ) async throws -> [[DepthObservation]] {
        try await observe(windows: windows, size: FrameSize(square: side), progress: progress)
    }

    public func observe(
        windows: [[[UInt8]]], side: Int,
        progress: @escaping @Sendable (Int, Int) async -> Void = { _, _ in },
        onWindow: @escaping @Sendable (Int, [DepthObservation]) async throws -> Void
    ) async throws {
        try await observe(windows: windows, size: FrameSize(square: side), progress: progress, onWindow: onWindow)
    }

    /// Reconstructs one window of RGBA views at the preview size.
    public func observe(
        frames: [[UInt8]],
        progress: @Sendable (Int, Int) async -> Void = { _, _ in }
    ) async throws -> [DepthObservation] {
        try await observe(windows: [frames], size: previewSize(), progress: progress)[0]
    }

    /// Reconstructs several windows and returns each window's observations in order.
    public func observe(
        windows: [[[UInt8]]], size: FrameSize,
        progress: @Sendable (Int, Int) async -> Void = { _, _ in }
    ) async throws -> [[DepthObservation]] {
        try validate(windows, size: size)
        let stages = try loadStages()
        if let resident = try pipelineModels(stages, size: size, windows: windows.count) {
            // The pipeline awaits every window before returning, so `progress` does not outlive the call.
            return try await withoutActuallyEscaping(progress) { progress in
                try await pipelined(
                    windows: windows, size: size, stages: stages, models: resident.models,
                    loading: resident.loading, progress: progress, onWindow: nil
                )
            }
        }
        return try await observeStageByStage(windows: windows, size: size, progress: progress)
    }

    /// Reconstructs a whole pass and hands each window's observations to `onWindow` in window order
    /// as soon as they are ready, while later windows still run. At most two windows' attention
    /// features are in memory at a time, however many windows there are.
    ///
    /// `progress` receives the completed and total model predictions of the pass.
    public func observe(
        windows: [[[UInt8]]], size: FrameSize,
        progress: @escaping @Sendable (Int, Int) async -> Void = { _, _ in },
        onWindow: @escaping @Sendable (Int, [DepthObservation]) async throws -> Void
    ) async throws {
        try validate(windows, size: size)
        let stages = try loadStages()
        if let resident = try pipelineModels(stages, size: size, windows: windows.count) {
            _ = try await pipelined(
                windows: windows, size: size, stages: stages, models: resident.models,
                loading: resident.loading, progress: progress, onWindow: onWindow
            )
            return
        }
        // Without room for every stage, run the stages of a few windows at a time, loading each model once per batch.
        let batches = stride(from: 0, to: windows.count, by: Self.windowsInFlight).map {
            $0..<min($0 + Self.windowsInFlight, windows.count)
        }
        for (batchIndex, batch) in batches.enumerated() {
            let batchCount = batches.count
            let observations = try await observeStageByStage(
                windows: Array(windows[batch]), size: size
            ) { completed, total in
                await progress(batchIndex * total + completed, batchCount * total)
            }
            for (index, window) in zip(batch, observations) {
                try await onWindow(index, window)
            }
        }
    }

    private func validate(_ windows: [[[UInt8]]], size: FrameSize) throws {
        guard try [previewSize(), detailSize()].contains(size),
              windows.allSatisfy({ $0.count == ModelInput.framesPerWindow && $0.allSatisfy { $0.count == size.pixelCount * 4 } }) else {
            throw ReconstructionError.invalidFrame
        }
    }

    /// Runs one stage at a time over all windows, so each model loads once per call even when
    /// memory does not allow keeping models loaded.
    private func observeStageByStage(
        windows: [[[UInt8]]], size: FrameSize,
        progress: @Sendable (Int, Int) async -> Void
    ) async throws -> [[DepthObservation]] {
        let stages = try loadStages()
        let backbone = stages.backboneStages
        guard let depth = stages.depthStage else { throw ReconstructionError.missingModels }
        let camera = predictsCameraPose ? stages.cameraStage : nil
        if predictsCameraPose, camera == nil { throw ReconstructionError.missingModels }
        // Load one stage at a time and retain only the four taps used by dense depth.
        var next = try windows.map { try imageTensor($0, size: size) }
        var taps = [[MLMultiArray]](repeating: [], count: windows.count)
        var metrics = InferenceMetrics(size: size, windows: windows.count)
        let activeCount = backbone.count + (camera != nil ? 1 : 0) + 1
        let total = activeCount + ModelInput.framesPerWindow - 1
        for (index, stage) in backbone.enumerated() {
            try Task.checkCancellation()
            await progress(index, total)
            let model = try load(stage, size: size, time: &metrics.loading)
            for window in windows.indices {
                try Task.checkCancellation()
                let values = try predict(stage, with: model, arrays: [next[window]], metrics: &metrics)
                next[window] = values[0]
                if values.count == 2 { taps[window].append(values[1]) }
            }
        }
        next.removeAll()

        guard taps.allSatisfy({ $0.count == 4 }) else {
            throw ReconstructionError.missingModels
        }

        var poses = [MLMultiArray?](repeating: nil, count: windows.count)
        if let camera {
            await progress(backbone.count, total)
            try Task.checkCancellation()
            let model = try load(camera, size: size, time: &metrics.loading)
            for window in taps.indices {
                try Task.checkCancellation()
                poses[window] = try predict(camera, with: model, arrays: [taps[window][3]], metrics: &metrics)[0]
            }
        }
        try Task.checkCancellation()
        let depthModel = try load(depth, size: size, time: &metrics.loading)
        var observations = [[DepthObservation]](repeating: [], count: windows.count)
        var completedFrames = 0
        let totalFrames = windows.count * ModelInput.framesPerWindow
        let depthStepBase = backbone.count + (camera != nil ? 1 : 0)
        for window in windows.indices {
            observations[window].reserveCapacity(ModelInput.framesPerWindow)
            for index in 0..<ModelInput.framesPerWindow {
                try Task.checkCancellation()
                let progressStep = depthStepBase + completedFrames * ModelInput.framesPerWindow / max(totalFrames, 1)
                await progress(progressStep, total)
                let features = try taps[window].map { try frameTap($0, index: index, size: size) }
                let values = try predict(depth, with: depthModel, arrays: features, metrics: &metrics)
                observations[window].append(try observation(
                    for: windows[window][index], size: size, index: index,
                    depth: values[0], confidence: values[1], pose: poses[window]
                ))
                completedFrames += 1
            }
            // Free this window's attention tensors as soon as its depth maps are produced.
            taps[window].removeAll()
        }
        await progress(total, total)
        metrics.availableMemory = Self.availableMemory()
        metrics.thermalState = ProcessInfo.processInfo.thermalState
        lastMetrics = metrics
        if size == (try previewSize()) { isPrepared = true }
        logger.notice("\(metrics.summary, privacy: .public)")
        return observations
    }

    /// Loads the preview models ahead of the first window.
    public func preload() throws {
        var time = Duration.zero
        for stage in try loadStages().activeStages(predictingCameraPose: predictsCameraPose) {
            try Task.checkCancellation()
            _ = try load(stage, size: previewSize(), time: &time)
        }
        logger.notice("Preloaded preview models in \(time, privacy: .public)")
    }

    /// Loads preview stages and runs one dummy window through Core ML so first-run graph compilation
    /// finishes before scanning begins. Idempotent while preview models stay resident.
    @discardableResult
    public func prepare() async throws -> PreparationMetrics {
        let size = try previewSize()
        if isPrepared, loadedSize == size { return PreparationMetrics() }
        var metrics = PreparationMetrics()
        for stage in try loadStages().activeStages(predictingCameraPose: predictsCameraPose) {
            try Task.checkCancellation()
            _ = try load(stage, size: size, time: &metrics.loading)
        }
        let previousMetrics = lastMetrics
        defer { lastMetrics = previousMetrics }
        let warmStart = ContinuousClock.now
        let dummy = [UInt8](repeating: 128, count: size.pixelCount * 4)
        let window = [[UInt8]](repeating: dummy, count: ModelInput.framesPerWindow)
        _ = try await observe(windows: [window], size: size)
        metrics.warmUp = warmStart.duration(to: .now)
        isPrepared = true
        logger.notice("Prepared preview models: \(metrics.summary, privacy: .public)")
        return metrics
    }

    // MARK: - Pipelined windows

    private enum PipelineEvent: Sendable {
        /// The window finished its leading Neural Engine stages, so the next window may start them.
        case leadingStagesDone
        case finished(Int, [DepthObservation], [String: Duration])
        case failed(any Error)
    }

    /// Loads every stage of `size` and returns them when pipelining applies and all of them stay
    /// loaded. Returns `nil` to fall back to running one stage at a time.
    private func pipelineModels(
        _ stages: [ModelStage], size: FrameSize, windows: Int
    ) throws -> (models: [String: SharedModel], loading: Duration)? {
        let active = stages.activeStages(predictingCameraPose: predictsCameraPose)
        let alreadyResident = loadedSize == size && active.allSatisfy { loaded[$0.name] != nil }
        guard pipelinesWindows, windows > 1,
              alreadyResident || Self.availableMemory() > Self.reservedMemory else {
            return nil
        }
        var time = Duration.zero
        var models: [String: SharedModel] = [:]
        for stage in active {
            try Task.checkCancellation()
            models[stage.name] = SharedModel(model: try load(stage, size: size, time: &time))
        }
        // `load` only keeps models while memory allows. Pipelining needs all of them at once.
        guard loadedSize == size, active.allSatisfy({ loaded[$0.name] != nil }) else { return nil }
        return (models, time)
    }

    /// Runs up to `windowsInFlight` windows at once. A window starts once the previous one has passed
    /// its leading Neural Engine stages, so the windows stay staggered: while one runs attention on
    /// the GPU, the next encodes its images on the Neural Engine, and the previous one predicts depth.
    private func pipelined(
        windows: [[[UInt8]]], size: FrameSize, stages: [ModelStage], models: [String: SharedModel],
        loading: Duration,
        progress: @escaping @Sendable (Int, Int) async -> Void,
        onWindow: (@Sendable (Int, [DepthObservation]) async throws -> Void)?
    ) async throws -> [[DepthObservation]] {
        let started = ContinuousClock.now
        var metrics = InferenceMetrics(size: size, windows: windows.count)
        metrics.loading = loading
        let backbone = stages.backboneStages.count
        let leading = min(max(1, stages.backboneStages.prefix(while: \.usesNeuralEngine).count), backbone)
        let cameraSteps = predictsCameraPose ? 1 : 0
        let perWindow = backbone + cameraSteps + ModelInput.framesPerWindow
        let total = windows.count * perWindow
        let counter = PredictionCounter()
        let report: @Sendable () async -> Void = {
            let completed = await counter.increment()
            await progress(completed, total)
        }

        let (events, eventSink) = AsyncStream.makeStream(of: PipelineEvent.self)
        let (deliveries, deliverySink) = AsyncStream.makeStream(of: (Int, [DepthObservation]).self)
        var results = [[DepthObservation]](repeating: [], count: onWindow == nil ? windows.count : 0)
        var delivered = 0
        try await withThrowingTaskGroup(of: Void.self) { group in
            if let onWindow {
                // Deliver in order on a separate task, so the caller's work overlaps later windows.
                group.addTask {
                    do {
                        for await (index, observations) in deliveries {
                            try await onWindow(index, observations)
                        }
                    } catch {
                        eventSink.yield(.failed(error))
                        throw error
                    }
                }
            }
            var next = 0, running = 0, leadingBusy = false
            var ready: [Int: [DepthObservation]] = [:]
            var iterator = events.makeAsyncIterator()
            while delivered < windows.count {
                while next < windows.count, running < Self.windowsInFlight, !leadingBusy {
                    let index = next, frames = windows[index]
                    group.addTask {
                        await self.runWindow(
                            index, frames: frames, size: size, stages: stages, models: models,
                            leading: leading, events: eventSink, report: report
                        )
                    }
                    next += 1
                    running += 1
                    leadingBusy = true
                }
                guard let event = await iterator.next() else { break }
                switch event {
                case .leadingStagesDone:
                    leadingBusy = false
                case .finished(let index, let observations, let stageTimes):
                    running -= 1
                    for (name, duration) in stageTimes { metrics.stages[name, default: .zero] += duration }
                    ready[index] = observations
                    while let observations = ready.removeValue(forKey: delivered) {
                        if onWindow == nil {
                            results[delivered] = observations
                        } else {
                            deliverySink.yield((delivered, observations))
                        }
                        delivered += 1
                    }
                case .failed(let error):
                    deliverySink.finish()
                    throw error
                }
            }
            deliverySink.finish()
            try await group.waitForAll()
        }
        eventSink.finish()
        try Task.checkCancellation()
        guard delivered == windows.count else { throw CancellationError() }

        metrics.elapsed = started.duration(to: .now)
        metrics.availableMemory = Self.availableMemory()
        metrics.thermalState = ProcessInfo.processInfo.thermalState
        lastMetrics = metrics
        if size == (try previewSize()) { isPrepared = true }
        logger.notice("\(metrics.summary, privacy: .public)")
        return results
    }

    private func runWindow(
        _ index: Int, frames: [[UInt8]], size: FrameSize, stages: [ModelStage], models: [String: SharedModel],
        leading: Int, events: AsyncStream<PipelineEvent>.Continuation, report: @Sendable () async -> Void
    ) async {
        do {
            var stageTimes: [String: Duration] = [:]
            var next = try imageTensor(frames, size: size)
            var taps: [MLMultiArray] = []
            for (position, stage) in stages.backboneStages.enumerated() {
                try Task.checkCancellation()
                let values = try await predict(stage, with: try model(stage, in: models), arrays: [next], timings: &stageTimes)
                next = values[0]
                if values.count == 2 { taps.append(values[1]) }
                if position + 1 == leading { events.yield(.leadingStagesDone) }
                await report()
            }
            guard taps.count == 4, let depth = stages.depthStage else {
                throw ReconstructionError.missingModels
            }
            let pose: MLMultiArray?
            if predictsCameraPose {
                guard let camera = stages.cameraStage else { throw ReconstructionError.missingModels }
                try Task.checkCancellation()
                pose = try await predict(camera, with: try model(camera, in: models), arrays: [taps[3]], timings: &stageTimes)[0]
                await report()
            } else {
                pose = nil
            }
            var observations: [DepthObservation] = []
            observations.reserveCapacity(ModelInput.framesPerWindow)
            for frame in 0..<ModelInput.framesPerWindow {
                try Task.checkCancellation()
                let features = try taps.map { try frameTap($0, index: frame, size: size) }
                let values = try await predict(depth, with: try model(depth, in: models), arrays: features, timings: &stageTimes)
                observations.append(try observation(
                    for: frames[frame], size: size, index: frame,
                    depth: values[0], confidence: values[1], pose: pose
                ))
                await report()
            }
            events.yield(.finished(index, observations, stageTimes))
        } catch {
            events.yield(.failed(error))
        }
    }

    private func model(_ stage: ModelStage, in models: [String: SharedModel]) throws -> SharedModel {
        guard let model = models[stage.name] else { throw ReconstructionError.missingModels }
        return model
    }

    /// Predicts asynchronously, so other windows can use the other compute units meanwhile.
    private func predict(
        _ stage: ModelStage, with model: SharedModel, arrays: [MLMultiArray], timings: inout [String: Duration]
    ) async throws -> [MLMultiArray] {
        guard stage.inputs.count == arrays.count else {
            throw ReconstructionError.incompatibleModel(stage.name)
        }
        let input = SharedFeatures(
            provider: try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: zip(stage.inputs, arrays)))
        )
        let started = ContinuousClock.now
        let output = try await model.prediction(from: input)
        timings[stage.name, default: .zero] += started.duration(to: .now)
        return try stage.outputs.map { outputName in
            guard let array = output.provider.featureValue(for: outputName)?.multiArrayValue else {
                throw ReconstructionError.incompatibleModel(stage.name)
            }
            return array
        }
    }

    private func loadStages() throws -> [ModelStage] {
        if let cachedStages { return cachedStages }
        let stages = try ModelStage.load(from: models)
        cachedStages = stages
        return stages
    }

    /// Frees cached models, for example before memory-heavy fusion.
    public func releaseModels() {
        loaded.removeAll()
        isPrepared = false
    }

    func effectiveComputeUnits(for stage: ModelStage) -> MLComputeUnits {
        // When the caller asks for GPU (the default), still allow ANE-native stages
        // (FP16 ImageTokens/DenseDepth and int8 per-channel ImageAttention) to use the Neural Engine
        // while keeping 4-bit attention and pose stages on GPU to avoid ANE<->GPU ping-pong.
        if computeUnits == .cpuAndGPU, stage.usesNeuralEngine {
            return .all
        }
        return computeUnits
    }

    private func load(_ stage: ModelStage, size: FrameSize, time: inout Duration) throws -> MLModel {
        guard let url = models.url(stage.name, extension: "mlmodelc") else {
            throw ReconstructionError.incompatibleModel(stage.name)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = effectiveComputeUnits(for: stage)
        // Both input sizes share one set of weights.
        configuration.functionName = try functionName(for: size)
        if loadedSize != size { releaseModels() }
        loadedSize = size
        if let model = loaded[stage.name] { return model }
        let started = ContinuousClock.now
        defer { time += started.duration(to: .now) }
        let model: MLModel
        do {
            model = try autoreleasepool { try MLModel(contentsOf: url, configuration: configuration) }
        } catch where configuration.computeUnits != computeUnits {
            // Fall back cleanly if the Neural Engine cannot load a multifunction stage on this device.
            configuration.computeUnits = computeUnits
            model = try autoreleasepool { try MLModel(contentsOf: url, configuration: configuration) }
        }
        // Loading takes longer than predicting, so keep models while memory allows.
        let available = Self.availableMemory()
        if available > Self.reservedMemory {
            loaded[stage.name] = model
        } else if available < Self.reservedMemory / 2 {
            loaded.removeAll()
        }
        return model
    }

    private func predict(
        _ stage: ModelStage, with model: MLModel, arrays: [MLMultiArray], metrics: inout InferenceMetrics
    ) throws -> [MLMultiArray] {
        try autoreleasepool {
            guard stage.inputs.count == arrays.count else {
                throw ReconstructionError.incompatibleModel(stage.name)
            }
            let input = try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: zip(stage.inputs, arrays)))
            let started = ContinuousClock.now
            let output = try model.prediction(from: input)
            metrics.stages[stage.name, default: .zero] += started.duration(to: .now)
            return try stage.outputs.map { outputName in
                guard let array = output.featureValue(for: outputName)?.multiArrayValue else {
                    throw ReconstructionError.incompatibleModel(stage.name)
                }
                return array
            }
        }
    }

    private func imageTensor(_ frames: [[UInt8]], size: FrameSize) throws -> MLMultiArray {
        try CoreMLInferenceHelpers.imageTensor(frames, size: size)
    }

    private func frameTap(_ tensor: MLMultiArray, index: Int, size: FrameSize) throws -> MLMultiArray {
        let tokens = (size.width / 14) * (size.height / 14) + 6
        let channels = Self.channels
        let shape = [ModelInput.framesPerWindow, tokens, channels]
        guard tensor.shape.map(\.intValue) == shape, tensor.dataType == .float32 else {
            throw ReconstructionError.incompatibleModel("Attention features")
        }
        let strides = tensor.strides.map(\.intValue)
        if tensor.pixelBuffer == nil, strides[2] == 1, strides[1] == channels {
            let byteOffset = index * strides[0] * MemoryLayout<Float>.stride
            let pointer = tensor.dataPointer.advanced(by: byteOffset)
            return try MLMultiArray(
                dataPointer: pointer,
                shape: [1, NSNumber(value: tokens), NSNumber(value: channels)],
                dataType: .float32,
                strides: [NSNumber(value: strides[0]), NSNumber(value: channels), 1],
                deallocator: { _ in _ = tensor }
            )
        }
        let copy = try MLMultiArray(shape: [1, NSNumber(value: tokens), NSNumber(value: channels)], dataType: .float32)
        copy.withUnsafeMutableBufferPointer(ofType: Float.self) { destination, outputStrides in
            tensor.withUnsafeBufferPointer(ofType: Float.self) { input in
                let base = index * strides[0]
                if let dst = destination.baseAddress, let src = input.baseAddress,
                   strides[2] == 1, outputStrides[2] == 1 {
                    if strides[1] == channels, outputStrides[1] == channels {
                        dst.update(from: src.advanced(by: base), count: tokens * channels)
                    } else {
                        for token in 0..<tokens {
                            dst.advanced(by: token * outputStrides[1])
                                .update(from: src.advanced(by: base + token * strides[1]), count: channels)
                        }
                    }
                } else {
                    for token in 0..<tokens {
                        let source = base + token * strides[1]
                        let target = token * outputStrides[1]
                        for channel in 0..<channels {
                            destination[target + channel * outputStrides[2]] = input[source + channel * strides[2]]
                        }
                    }
                }
            }
        }
        return copy
    }

    private func observation(
        for frame: [UInt8], size: FrameSize, index: Int, depth: MLMultiArray, confidence: MLMultiArray, pose: MLMultiArray?
    ) throws -> DepthObservation {
        try CoreMLInferenceHelpers.observation(
            for: frame, size: size, poseCount: ModelInput.framesPerWindow, poseIndex: index,
            depth: depth, confidence: confidence, pose: pose, modelLabel: "Depth or camera pose"
        )
    }

    private static func availableMemory() -> Int {
        CoreMLInferenceHelpers.availableMemory()
    }
}

/// Counts completed predictions across concurrently running windows.
private actor PredictionCounter {
    private var completed = 0

    func increment() -> Int {
        completed += 1
        return completed
    }
}

/// A loaded stage shared by concurrently running windows. Core ML's asynchronous prediction API
/// is thread-safe and may run several predictions of one model at a time.
private struct SharedModel: @unchecked Sendable {
    let model: MLModel

    func prediction(from input: SharedFeatures) async throws -> SharedFeatures {
        SharedFeatures(provider: try await model.prediction(from: input.provider))
    }
}

/// Inputs and outputs of one prediction, owned by one window at a time.
private struct SharedFeatures: @unchecked Sendable {
    let provider: MLFeatureProvider
}
