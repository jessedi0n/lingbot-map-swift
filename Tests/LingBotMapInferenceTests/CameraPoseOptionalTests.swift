import CoreML
import Foundation
import LingBotMapCore
import Testing
@testable import LingBotMapInference

@Suite struct CameraPoseOptionalTests {
    @Test func reconstructionManifestAllowsOptionalCameraPose() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "ManifestTest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let baseStages: [[String: Any]] = [
            ["name": "ImageTokens", "inputs": ["rgb"], "outputs": ["tokens"]],
            ["name": "SceneAttention05", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "SceneAttention12", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "SceneAttention18", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "SceneAttention24", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "DenseDepth", "inputs": ["tap0", "tap1", "tap2", "tap3"], "outputs": ["depth", "confidence"]],
        ]
        let withoutCamera = try JSONSerialization.data(withJSONObject: baseStages)
        try withoutCamera.write(to: dir.appending(component: "ReconstructionStages.json"))
        let parsedWithout = try ModelStage.load(from: .directory(dir))
        #expect(parsedWithout.cameraStage == nil)
        #expect(parsedWithout.depthStage?.name == "DenseDepth")
        #expect(parsedWithout.backboneStages.count == 5)

        let withCamera = try JSONSerialization.data(
            withJSONObject: baseStages + [["name": "CameraPose", "inputs": ["last_tap"], "outputs": ["pose"]]]
        )
        try withCamera.write(to: dir.appending(component: "ReconstructionStages.json"))
        let parsedWith = try ModelStage.load(from: .directory(dir))
        #expect(parsedWith.cameraStage?.name == "CameraPose")
        #expect(parsedWith.depthStage?.name == "DenseDepth")
        #expect(parsedWith.activeStages(predictingCameraPose: false).map(\.name) == parsedWithout.map(\.name))
        #expect(parsedWith.activeStages(predictingCameraPose: true).count == parsedWithout.count + 1)

        let legacy = ReconstructionEngine(models: .directory(dir))
        #expect(try await legacy.previewSize() == ModelInput.previewSize)
        #expect(try await legacy.detailSize() == ModelInput.detailSize)
        var rectangularStages = baseStages
        rectangularStages[0]["inputSize"] = ["width": 224, "height": 168]
        rectangularStages[0]["detailSize"] = ["width": 448, "height": 336]
        try JSONSerialization.data(withJSONObject: rectangularStages)
            .write(to: dir.appending(component: "ReconstructionStages.json"))
        let rectangular = ReconstructionEngine(models: .directory(dir))
        #expect(try await rectangular.previewSize() == FrameSize(width: 224, height: 168))
        #expect(try await rectangular.detailSize() == FrameSize(width: 448, height: 336))
        #expect(try await rectangular.functionName(for: FrameSize(width: 448, height: 336)) == "detail")
        #expect(try await rectangular.functionName(for: FrameSize(width: 224, height: 168)) == nil)
    }

    /// Merged streaming packs keep the single-frame `stream` function as the default, so batched
    /// windows at any size must use `detail`, including 1.0 packs without `streamingDefault`.
    @Test func mergedStreamingPackRoutesWindowsToDetail() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "UnifiedTest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let backbone: [[String: Any]] = [
            ["name": "ImageTokens", "inputs": ["rgb"], "outputs": ["tokens"]],
            ["name": "SceneAttention05", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "SceneAttention12", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "SceneAttention18", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "SceneAttention24", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"]],
            ["name": "DenseDepth", "inputs": ["tap0", "tap1", "tap2", "tap3"], "outputs": ["depth", "confidence"]],
        ]
        func write(stages: [[String: Any]], streaming: [String: Any]?) throws {
            try JSONSerialization.data(withJSONObject: stages).write(to: dir.appending(component: "ReconstructionStages.json"))
            let streamingURL = dir.appending(component: "StreamingStages.json")
            try? FileManager.default.removeItem(at: streamingURL)
            if let streaming { try JSONSerialization.data(withJSONObject: streaming).write(to: streamingURL) }
        }

        // A 1.0 unified pack: square sides only, `stream` marked in the streaming manifest.
        try write(stages: backbone, streaming: [
            "side": 224, "maxFrames": 12, "tokensPerFrame": 262, "functionName": "stream", "stages": backbone,
        ])
        let legacy = ReconstructionEngine(models: .directory(dir))
        #expect(try await legacy.previewSize() == ModelInput.detailSize)
        #expect(try await legacy.detailSize() == ModelInput.detailSize)
        #expect(try await legacy.functionName(for: ModelInput.detailSize) == "detail")

        // A rectangular pack written by the current merge script.
        var stages = backbone
        stages[0]["detailSize"] = ["width": 448, "height": 336]
        stages[0]["streamingDefault"] = true
        try write(stages: stages, streaming: [
            "width": 224, "height": 168, "maxFrames": 12, "tokensPerFrame": 198, "functionName": "stream", "stages": backbone,
        ])
        let rectangular = ReconstructionEngine(models: .directory(dir))
        let detail = FrameSize(width: 448, height: 336)
        #expect(try await rectangular.previewSize() == detail)
        #expect(try await rectangular.detailSize() == detail)
        #expect(try await rectangular.functionName(for: detail) == "detail")

        // A standalone stateless square export keeps its 224 px default function.
        try write(stages: backbone, streaming: nil)
        let standalone = ReconstructionEngine(models: .directory(dir))
        #expect(try await standalone.previewSize() == ModelInput.previewSize)
        #expect(try await standalone.functionName(for: ModelInput.previewSize) == nil)
        #expect(try await standalone.functionName(for: ModelInput.detailSize) == "detail")
    }

    @Test func streamingManifestAllowsOptionalCameraPose() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "StreamManifestTest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let backbone: [[String: Any]] = [
            ["name": "ImageTokens", "inputs": ["rgb"], "outputs": ["tokens"]],
            ["name": "SceneAttention05", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"], "stateful": true],
            ["name": "SceneAttention12", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"], "stateful": true],
            ["name": "SceneAttention18", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"], "stateful": true],
            ["name": "SceneAttention24", "inputs": ["tokens"], "outputs": ["next_tokens", "tap"], "stateful": true],
        ]
        let depth: [String: Any] = ["name": "DenseDepth", "inputs": ["tap0", "tap1", "tap2", "tap3"], "outputs": ["depth", "confidence"]]
        let camera: [String: Any] = ["name": "CameraPose", "inputs": ["last_tap"], "outputs": ["pose"], "stateful": true]

        let manifestWithout: [String: Any] = [
            "side": 224, "maxFrames": 12, "tokensPerFrame": 262, "stages": backbone + [depth],
        ]
        try JSONSerialization.data(withJSONObject: manifestWithout)
            .write(to: dir.appending(component: "StreamingStages.json"))
        let parsedWithout = try StreamingManifest.load(from: .directory(dir))
        #expect(parsedWithout.cameraStage == nil)
        #expect(parsedWithout.size == ModelInput.previewSize)
        #expect(parsedWithout.depthStage?.name == "DenseDepth")
        #expect(parsedWithout.backboneStages.count == 5)

        let manifestWith: [String: Any] = [
            "width": 224, "height": 168, "maxFrames": 12, "tokensPerFrame": 198, "stages": backbone + [camera, depth],
        ]
        try JSONSerialization.data(withJSONObject: manifestWith)
            .write(to: dir.appending(component: "StreamingStages.json"))
        let parsedWith = try StreamingManifest.load(from: .directory(dir))
        #expect(parsedWith.cameraStage?.name == "CameraPose")
        #expect(parsedWith.size == FrameSize(width: 224, height: 168))
        #expect(parsedWith.activeStages(predictingCameraPose: false).map(\.name) == parsedWithout.stages.map(\.name))
    }

    @Test func depthValidationWithoutCameraPoseRejectsInvalidDepth() throws {
        let size = FrameSize(width: 4, height: 3)
        let rgb = (0..<(size.pixelCount * 4)).map(UInt8.init)
        let tensor = try CoreMLInferenceHelpers.imageTensor([rgb], size: size)
        #expect(tensor.shape == [1, 3, 3, 4])
        #expect(abs(tensor[[0, 2, 2, 3]].floatValue - Float(46) / 255) < 1e-6)
        let validDepth = try MLMultiArray(shape: [1, 1, 3, 4, 1], dataType: .float32)
        let validConf = try MLMultiArray(shape: [1, 1, 3, 4], dataType: .float32)
        for i in 0..<size.pixelCount {
            validDepth[i] = NSNumber(value: i + 1)
            validConf[i] = NSNumber(value: Float(i) / 2 + 1)
        }
        let obs = try CoreMLInferenceHelpers.observation(
            for: rgb, size: size, poseCount: 1, poseIndex: 0,
            depth: validDepth, confidence: validConf, pose: nil, modelLabel: "Test"
        )
        #expect(obs.translation == .zero)
        #expect(obs.fieldOfView == .zero)
        #expect(obs.size == size)
        #expect(obs.depth == (1...size.pixelCount).map(Float.init))
        #expect(obs.confidence.last == 6.5)

        validDepth[0] = NSNumber(value: Float.nan)
        #expect(throws: ReconstructionError.invalidGeometry) {
            _ = try CoreMLInferenceHelpers.observation(
                for: rgb, size: size, poseCount: 1, poseIndex: 0,
                depth: validDepth, confidence: validConf, pose: nil, modelLabel: "Test"
            )
        }
    }
}
