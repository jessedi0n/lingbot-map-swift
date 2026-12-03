import CoreML
import Foundation
import LingBotMapCore
import OSLog
#if os(iOS)
import os
#endif
import simd

/// Manifest describing a single-frame streaming Core ML export (`StreamingStages.json`).
struct StreamingManifest: Decodable, Sendable {
    struct Stage: Decodable, Sendable {
        let name: String
        let inputs: [String]
        let outputs: [String]
        let preferNeuralEngine: Bool?
        let stateful: Bool?

        var usesNeuralEngine: Bool { preferNeuralEngine ?? false }
        var isStateful: Bool { stateful ?? false }
    }

    private let side: Int?
    private let width: Int?
    private let height: Int?
    let maxFrames: Int
    let maxPositions: Int?
    let tokensPerFrame: Int
    let functionName: String?
    let stages: [Stage]

    var size: FrameSize? {
        switch (width, height) {
        case (let width?, let height?): FrameSize(width: width, height: height)
        case (nil, nil): side.map(FrameSize.init(square:))
        default: nil
        }
    }

    static func load(from models: ModelLocation) throws -> Self {
        guard let url = models.url("StreamingStages", extension: "json") else {
            throw ReconstructionError.missingModels
        }
        let manifest = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        guard let size = manifest.size, size.isModelInput,
              manifest.tokensPerFrame == (size.width / 14) * (size.height / 14) + 6,
              manifest.stages.first?.name == "ImageTokens",
              manifest.stages.last?.name == "DenseDepth",
              manifest.stages.count(where: { $0.outputs.contains("tap") }) == 4,
              manifest.maxFrames >= 2 else {
            throw ReconstructionError.incompatibleModel("Streaming manifest")
        }
        return manifest
    }

    var cameraStage: Stage? { stages.dropLast().last?.name == "CameraPose" ? stages.dropLast().last : nil }
    var depthStage: Stage? { stages.last?.name == "DenseDepth" ? stages.last : nil }
    var backboneStages: ArraySlice<Stage> { stages.dropLast(cameraStage != nil ? 2 : 1) }

    func activeStages(predictingCameraPose: Bool) -> [Stage] {
        predictingCameraPose ? stages : stages.filter { $0.name != "CameraPose" }
    }
}

/// Runs single-frame streaming LingBot-Map inference with persistent Core ML `MLState` KV caches.
/// Each incoming camera view is processed once, attending causally to the pinned anchor frame
/// (slot 0) and a bounded ring buffer of recent frames for consistent global scale.
@available(iOS 18.0, macOS 15.0, *)
public actor StreamingReconstructionEngine {
    let models: ModelLocation
    let computeUnits: MLComputeUnits
    let predictsCameraPose: Bool
    private var manifest: StreamingManifest?
    private var loaded: [String: MLModel] = [:]
    private var states: [String: MLState] = [:]
    private var cachedMaskActiveSlots = -1
    private var cachedAttnMask: MLMultiArray?
    private var cachedCamMask: MLMultiArray?
    /// Set while a frame is mutating `MLState` KV caches so a mid-frame error or cancellation
    /// automatically resets stale partial state before the next frame runs.
    private var isStateDirty = false
    private let logger = Logger(subsystem: "LingBotMap", category: "streaming-inference")

    /// Total frames observed since initialization or the most recent `reset()`.
    private(set) var frameCount = 0
    /// True once all stages have been loaded and warmed up for inference.
    public private(set) var isPrepared = false
    /// Measurements of the most recent `observe(frame:)` call.
    public private(set) var lastMetrics: InferenceMetrics?

    public init(
        models: ModelLocation = .bundle(.main), computeUnits: MLComputeUnits = .cpuAndGPU,
        predictsCameraPose: Bool = false
    ) {
        self.models = models
        self.computeUnits = computeUnits
        self.predictsCameraPose = predictsCameraPose
    }

    /// Returns `true` when `StreamingStages.json` is present at `models`.
    public static func isAvailable(at models: ModelLocation) -> Bool {
        models.url("StreamingStages", extension: "json") != nil
    }

    public func inputSide() throws -> Int {
        try inputSize().width
    }

    /// Input dimensions from `StreamingStages.json`.
    public func inputSize() throws -> FrameSize {
        let manifest = try loadManifest()
        guard let size = manifest.size else { throw ReconstructionError.incompatibleModel("Streaming manifest") }
        return size
    }

    /// Loads every streaming stage and initializes its `MLState` KV cache ahead of the first frame.
    public func preload() throws {
        let manifest = try loadManifest()
        var time = Duration.zero
        for stage in manifest.activeStages(predictingCameraPose: predictsCameraPose) {
            try Task.checkCancellation()
            let model = try load(stage, time: &time)
            if stage.isStateful, states[stage.name] == nil {
                states[stage.name] = model.makeState()
            }
        }
        logger.notice("Preloaded streaming models in \(time, privacy: .public)")
    }

    /// Loads every stage and runs one dummy frame through Core ML so first-run graph compilation
    /// finishes before scanning begins, then resets all `MLState` KV caches cleanly. Idempotent.
    @discardableResult
    public func prepare() async throws -> PreparationMetrics {
        if isPrepared { return PreparationMetrics() }
        let manifest = try loadManifest()
        var metrics = PreparationMetrics()
        for stage in manifest.activeStages(predictingCameraPose: predictsCameraPose) {
            try Task.checkCancellation()
            let model = try load(stage, time: &metrics.loading)
            if stage.isStateful, states[stage.name] == nil {
                states[stage.name] = model.makeState()
            }
        }
        if frameCount == 0 {
            let previousMetrics = lastMetrics
            let warmStart = ContinuousClock.now
            defer {
                reset()
                lastMetrics = previousMetrics
            }
            let dummy = [UInt8](repeating: 128, count: try inputSize().pixelCount * 4)
            _ = try await observe(frame: dummy)
            metrics.warmUp = warmStart.duration(to: .now)
        }
        isPrepared = true
        logger.notice("Prepared streaming models: \(metrics.summary, privacy: .public)")
        return metrics
    }

    /// Resets the temporal KV caches for a new scan while keeping compiled models resident.
    public func reset() {
        frameCount = 0
        isStateDirty = false
        cachedMaskActiveSlots = -1
        cachedAttnMask = nil
        cachedCamMask = nil
        for (name, model) in loaded where states[name] != nil {
            states[name] = model.makeState()
        }
    }

    /// Frees cached models and KV states.
    public func releaseModels() {
        loaded.removeAll()
        states.removeAll()
        frameCount = 0
        isPrepared = false
        isStateDirty = false
        cachedMaskActiveSlots = -1
        cachedAttnMask = nil
        cachedCamMask = nil
    }

    /// Runs one RGBA frame through the stateful streaming pipeline and returns its depth, confidence, and pose.
    public func observe(frame: [UInt8]) async throws -> DepthObservation {
        if isStateDirty { reset() }
        let manifest = try loadManifest()
        let size = try inputSize()
        guard frame.count == size.pixelCount * 4 else {
            throw ReconstructionError.invalidFrame
        }

        // Pin slot 0 as the anchor/scale frame, then ring-buffer slots 1..<maxFrames.
        let slotIndex: Int
        if frameCount < manifest.maxFrames {
            slotIndex = frameCount
        } else {
            slotIndex = 1 + ((frameCount - 1) % (manifest.maxFrames - 1))
        }
        let activeSlots = min(frameCount + 1, manifest.maxFrames)
        let posIndex = min(frameCount, (manifest.maxPositions ?? manifest.maxFrames) - 1)
        let frameKindValue: Float = frameCount == 0 ? 0 : 1

        let slotTensor = try scalarInt32(Int32(slotIndex))
        let posTensor = try scalarInt32(Int32(posIndex))
        let kindTensor = try scalarFloat32(frameKindValue)
        let (attnMask, camMask) = try masks(activeSlots: activeSlots, manifest: manifest)

        var metrics = InferenceMetrics(size: size, windows: 1)
        var current = try imageTensor(frame, size: size)
        var taps: [MLMultiArray] = []
        taps.reserveCapacity(4)

        // Backbone stages: ImageTokens -> ImageAttention06..24 -> grouped (or per-block) SceneAttention.
        isStateDirty = true
        for stage in manifest.backboneStages {
            try Task.checkCancellation()
            let model = try load(stage, time: &metrics.loading)
            let feed: [String: MLMultiArray]
            if stage.isStateful {
                var statefulFeed: [String: MLMultiArray] = [
                    "tokens": current,
                    "slot": slotTensor,
                    "attn_mask": attnMask,
                ]
                if stage.inputs.contains("frame_pos") {
                    statefulFeed["frame_pos"] = posTensor
                }
                feed = statefulFeed
            } else if stage.inputs.count == 2 {
                feed = [
                    "tokens": current,
                    "frame_kind": kindTensor,
                ]
            } else {
                feed = [stage.inputs[0]: current]
            }
            let values = try predict(stage, with: model, feed: feed, metrics: &metrics)
            current = values[0]
            if values.count == 2 {
                taps.append(values[1])
            }
        }

        guard taps.count == 4,
              let depthStage = manifest.depthStage else {
            throw ReconstructionError.missingModels
        }

        let pose: MLMultiArray?
        if predictsCameraPose {
            guard let cameraStage = manifest.cameraStage else { throw ReconstructionError.missingModels }
            try Task.checkCancellation()
            let cameraModel = try load(cameraStage, time: &metrics.loading)
            pose = try predict(
                cameraStage,
                with: cameraModel,
                feed: ["last_tap": taps[3], "slot": slotTensor, "cam_mask": camMask],
                metrics: &metrics
            )[0]
        } else {
            pose = nil
        }

        try Task.checkCancellation()
        let depthModel = try load(depthStage, time: &metrics.loading)
        let depthFeed: [String: MLMultiArray] = [
            "tap0": taps[0],
            "tap1": taps[1],
            "tap2": taps[2],
            "tap3": taps[3],
        ]
        let depthValues = try predict(depthStage, with: depthModel, feed: depthFeed, metrics: &metrics)

        isStateDirty = false
        isPrepared = true
        frameCount += 1
        metrics.availableMemory = CoreMLInferenceHelpers.availableMemory()
        metrics.thermalState = ProcessInfo.processInfo.thermalState
        lastMetrics = metrics
        logger.notice("stream f\(self.frameCount - 1) slot \(slotIndex): \(metrics.summary, privacy: .public)")

        return try observation(
            for: frame,
            size: size,
            depth: depthValues[0],
            confidence: depthValues[1],
            pose: pose
        )
    }

    private func loadManifest() throws -> StreamingManifest {
        if let manifest { return manifest }
        let loaded = try StreamingManifest.load(from: models)
        manifest = loaded
        return loaded
    }

    private func load(_ stage: StreamingManifest.Stage, time: inout Duration) throws -> MLModel {
        if let model = loaded[stage.name] { return model }
        guard let url = models.url(stage.name, extension: "mlmodelc") else {
            throw ReconstructionError.incompatibleModel(stage.name)
        }
        let configuration = MLModelConfiguration()
        if let functionName = manifest?.functionName {
            configuration.functionName = functionName
        }
        if computeUnits == .cpuAndGPU, stage.usesNeuralEngine {
            configuration.computeUnits = .all
        } else {
            configuration.computeUnits = computeUnits
        }
        let started = ContinuousClock.now
        defer { time += started.duration(to: .now) }
        let model: MLModel
        do {
            model = try autoreleasepool { try MLModel(contentsOf: url, configuration: configuration) }
        } catch where configuration.computeUnits != computeUnits {
            configuration.computeUnits = computeUnits
            model = try autoreleasepool { try MLModel(contentsOf: url, configuration: configuration) }
        }
        loaded[stage.name] = model
        if stage.isStateful, states[stage.name] == nil {
            states[stage.name] = model.makeState()
        }
        return model
    }

    private func predict(
        _ stage: StreamingManifest.Stage,
        with model: MLModel,
        feed: [String: MLMultiArray],
        metrics: inout InferenceMetrics
    ) throws -> [MLMultiArray] {
        try autoreleasepool {
            let input = try MLDictionaryFeatureProvider(dictionary: feed)
            let started = ContinuousClock.now
            let output: MLFeatureProvider
            if stage.isStateful {
                let state = states[stage.name] ?? {
                    let created = model.makeState()
                    states[stage.name] = created
                    return created
                }()
                output = try model.prediction(from: input, using: state)
            } else {
                output = try model.prediction(from: input)
            }
            metrics.stages[stage.name, default: .zero] += started.duration(to: .now)
            return try stage.outputs.map { outputName in
                guard let array = output.featureValue(for: outputName)?.multiArrayValue else {
                    throw ReconstructionError.incompatibleModel(stage.name)
                }
                return array
            }
        }
    }

    private func masks(activeSlots: Int, manifest: StreamingManifest) throws -> (MLMultiArray, MLMultiArray) {
        if cachedMaskActiveSlots == activeSlots, let attn = cachedAttnMask, let cam = cachedCamMask {
            return (attn, cam)
        }
        let tokens = manifest.tokensPerFrame
        let totalKV = manifest.maxFrames * tokens
        let activeKV = activeSlots * tokens
        let attn = try MLMultiArray(
            shape: [1, 1, NSNumber(value: tokens), NSNumber(value: totalKV)],
            dataType: .float32
        )
        attn.withUnsafeMutableBufferPointer(ofType: Float.self) { values, strides in
            let s2 = strides[2], s3 = strides[3]
            if let base = values.baseAddress, s3 == 1, s2 == totalKV {
                for row in 0..<tokens {
                    let rowPtr = base.advanced(by: row * totalKV)
                    for col in 0..<activeKV { rowPtr[col] = 0 }
                    for col in activeKV..<totalKV { rowPtr[col] = -1e4 }
                }
            } else {
                for row in 0..<tokens {
                    let rowBase = row * s2
                    for col in 0..<totalKV {
                        values[rowBase + col * s3] = col < activeKV ? 0 : -1e4
                    }
                }
            }
        }
        let cam = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: manifest.maxFrames)], dataType: .float32)
        cam.withUnsafeMutableBufferPointer(ofType: Float.self) { values, strides in
            let s3 = strides[3]
            for col in 0..<manifest.maxFrames {
                values[col * s3] = col < activeSlots ? 0 : -1e4
            }
        }
        cachedMaskActiveSlots = activeSlots
        cachedAttnMask = attn
        cachedCamMask = cam
        return (attn, cam)
    }

    private func scalarInt32(_ value: Int32) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [1], dataType: .int32)
        array[0] = NSNumber(value: value)
        return array
    }

    private func scalarFloat32(_ value: Float) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [1], dataType: .float32)
        array[0] = NSNumber(value: value)
        return array
    }

    private func imageTensor(_ rgba: [UInt8], size: FrameSize) throws -> MLMultiArray {
        try CoreMLInferenceHelpers.imageTensor([rgba], size: size)
    }

    private func observation(
        for frame: [UInt8], size: FrameSize, depth: MLMultiArray, confidence: MLMultiArray, pose: MLMultiArray?
    ) throws -> DepthObservation {
        try CoreMLInferenceHelpers.observation(
            for: frame, size: size, poseCount: 1, poseIndex: 0,
            depth: depth, confidence: confidence, pose: pose, modelLabel: "Streaming depth or camera pose"
        )
    }
}
