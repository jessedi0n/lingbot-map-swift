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
    private var loaded: [String: MLModel] = [:]
    private var loadedSide = 0
    private var cachedStages: [ModelStage]?
    let models: ModelLocation
    let computeUnits: MLComputeUnits
    private let logger = Logger(subsystem: "LingBotMap", category: "inference")
    /// True once preview stages have been loaded and warmed up for inference.
    public private(set) var isPrepared = false
    /// Measurements of the most recent `observe` call.
    public private(set) var lastMetrics: InferenceMetrics?

    public init(models: ModelLocation = .bundle(.main), computeUnits: MLComputeUnits = .cpuAndGPU) {
        self.models = models
        self.computeUnits = computeUnits
    }

    /// Returns `true` when `ReconstructionStages.json` is present at `models`.
    public static func isAvailable(at models: ModelLocation) -> Bool {
        models.url("ReconstructionStages", extension: "json") != nil
    }

    /// Reconstructs one window of RGBA views at the preview size.
    public func observe(
        frames: [[UInt8]],
        progress: @Sendable (Int, Int) async -> Void = { _, _ in }
    ) async throws -> [DepthObservation] {
        try await observe(windows: [frames], side: ModelInput.previewSide, progress: progress)[0]
    }

    /// Reconstructs several windows stage by stage, so each model loads once per call.
    /// `side` is `ModelInput.previewSide` or `ModelInput.detailSide`.
    public func observe(
        windows: [[[UInt8]]], side: Int,
        progress: @Sendable (Int, Int) async -> Void = { _, _ in }
    ) async throws -> [[DepthObservation]] {
        let stages = try loadStages()
        guard [ModelInput.previewSide, ModelInput.detailSide].contains(side),
              windows.allSatisfy({ $0.count == ModelInput.framesPerWindow && $0.allSatisfy { $0.count == side * side * 4 } }) else {
            throw ReconstructionError.invalidFrame
        }

        // Load one stage at a time and retain only the four taps used by dense depth.
        var next = try windows.map { try imageTensor($0, side: side) }
        var taps = [[MLMultiArray]](repeating: [], count: windows.count)
        var metrics = InferenceMetrics(side: side, windows: windows.count)
        let total = stages.count + ModelInput.framesPerWindow - 1
        for (index, stage) in stages.dropLast(2).enumerated() {
            try Task.checkCancellation()
            await progress(index, total)
            let model = try load(stage, side: side, time: &metrics.loading)
            for window in windows.indices {
                try Task.checkCancellation()
                let values = try predict(stage, with: model, arrays: [next[window]], metrics: &metrics)
                next[window] = values[0]
                if values.count == 2 { taps[window].append(values[1]) }
            }
        }
        next.removeAll()

        guard taps.allSatisfy({ $0.count == 4 }), let depth = stages.dropLast().last, let camera = stages.last else {
            throw ReconstructionError.missingModels
        }

        await progress(stages.count - 2, total)
        try Task.checkCancellation()
        var poses: [MLMultiArray] = []
        do {
            let model = try load(camera, side: side, time: &metrics.loading)
            for window in taps {
                try Task.checkCancellation()
                poses.append(try predict(camera, with: model, arrays: [window[3]], metrics: &metrics)[0])
            }
        }
        try Task.checkCancellation()
        let depthModel = try load(depth, side: side, time: &metrics.loading)
        var observations = [[DepthObservation]](repeating: [], count: windows.count)
        var completedFrames = 0
        let totalFrames = windows.count * ModelInput.framesPerWindow
        for window in windows.indices {
            observations[window].reserveCapacity(ModelInput.framesPerWindow)
            for index in 0..<ModelInput.framesPerWindow {
                try Task.checkCancellation()
                let progressStep = stages.count - 1 + completedFrames * ModelInput.framesPerWindow / max(totalFrames, 1)
                await progress(progressStep, total)
                let features = try taps[window].map { try frameTap($0, index: index, side: side) }
                let values = try predict(depth, with: depthModel, arrays: features, metrics: &metrics)
                observations[window].append(try observation(
                    for: windows[window][index], side: side, index: index,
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
        if side == ModelInput.previewSide { isPrepared = true }
        logger.notice("\(metrics.summary, privacy: .public)")
        return observations
    }

    /// Loads the preview models ahead of the first window.
    public func preload() throws {
        var time = Duration.zero
        for stage in try loadStages() {
            try Task.checkCancellation()
            _ = try load(stage, side: ModelInput.previewSide, time: &time)
        }
        logger.notice("Preloaded preview models in \(time, privacy: .public)")
    }

    /// Loads preview stages and runs one dummy window through Core ML so first-run graph compilation
    /// finishes before scanning begins. Idempotent while preview models stay resident.
    @discardableResult
    public func prepare() async throws -> PreparationMetrics {
        if isPrepared, loadedSide == ModelInput.previewSide { return PreparationMetrics() }
        var metrics = PreparationMetrics()
        for stage in try loadStages() {
            try Task.checkCancellation()
            _ = try load(stage, side: ModelInput.previewSide, time: &metrics.loading)
        }
        let previousMetrics = lastMetrics
        defer { lastMetrics = previousMetrics }
        let warmStart = ContinuousClock.now
        let side = ModelInput.previewSide
        let dummy = [UInt8](repeating: 128, count: side * side * 4)
        let window = [[UInt8]](repeating: dummy, count: ModelInput.framesPerWindow)
        _ = try await observe(windows: [window], side: side)
        metrics.warmUp = warmStart.duration(to: .now)
        isPrepared = true
        logger.notice("Prepared preview models: \(metrics.summary, privacy: .public)")
        return metrics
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

    private func load(_ stage: ModelStage, side: Int, time: inout Duration) throws -> MLModel {
        guard let url = models.url(stage.name, extension: "mlmodelc") else {
            throw ReconstructionError.incompatibleModel(stage.name)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = effectiveComputeUnits(for: stage)
        // Both input sizes share one set of weights.
        if side != ModelInput.previewSide { configuration.functionName = "detail" }
        if loadedSide != side { releaseModels() }
        loadedSide = side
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

    private func imageTensor(_ frames: [[UInt8]], side: Int) throws -> MLMultiArray {
        try CoreMLInferenceHelpers.imageTensor(frames, side: side)
    }

    private func frameTap(_ tensor: MLMultiArray, index: Int, side: Int) throws -> MLMultiArray {
        let tokens = (side / 14) * (side / 14) + 6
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
        for frame: [UInt8], side: Int, index: Int, depth: MLMultiArray, confidence: MLMultiArray, pose: MLMultiArray
    ) throws -> DepthObservation {
        try CoreMLInferenceHelpers.observation(
            for: frame, side: side, poseCount: ModelInput.framesPerWindow, poseIndex: index,
            depth: depth, confidence: confidence, pose: pose, modelLabel: "Depth or camera pose"
        )
    }

    private static func availableMemory() -> Int {
        CoreMLInferenceHelpers.availableMemory()
    }
}
