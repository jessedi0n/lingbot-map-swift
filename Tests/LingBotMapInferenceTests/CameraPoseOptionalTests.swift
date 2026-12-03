import CoreML
import Foundation
import LingBotMapCore
import Testing
@testable import LingBotMapInference

@Suite struct CameraPoseOptionalTests {
    @Test func reconstructionManifestAllowsOptionalCameraPose() throws {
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
        #expect(parsedWithout.depthStage?.name == "DenseDepth")
        #expect(parsedWithout.backboneStages.count == 5)

        let manifestWith: [String: Any] = [
            "side": 224, "maxFrames": 12, "tokensPerFrame": 262, "stages": backbone + [camera, depth],
        ]
        try JSONSerialization.data(withJSONObject: manifestWith)
            .write(to: dir.appending(component: "StreamingStages.json"))
        let parsedWith = try StreamingManifest.load(from: .directory(dir))
        #expect(parsedWith.cameraStage?.name == "CameraPose")
        #expect(parsedWith.activeStages(predictingCameraPose: false).map(\.name) == parsedWithout.stages.map(\.name))
    }

    @Test func depthValidationWithoutCameraPoseRejectsInvalidDepth() throws {
        let side = 4
        let rgb = [UInt8](repeating: 128, count: side * side * 4)
        let validDepth = try MLMultiArray(shape: [1, 1, NSNumber(value: side), NSNumber(value: side), 1], dataType: .float32)
        let validConf = try MLMultiArray(shape: [1, 1, NSNumber(value: side), NSNumber(value: side)], dataType: .float32)
        for i in 0..<(side * side) {
            validDepth[i] = 1.5
            validConf[i] = 1.0
        }
        let obs = try CoreMLInferenceHelpers.observation(
            for: rgb, side: side, poseCount: 1, poseIndex: 0,
            depth: validDepth, confidence: validConf, pose: nil, modelLabel: "Test"
        )
        #expect(obs.translation == .zero)
        #expect(obs.fieldOfView == .zero)
        #expect(obs.depth.count == side * side)

        validDepth[0] = NSNumber(value: Float.nan)
        #expect(throws: ReconstructionError.invalidGeometry) {
            _ = try CoreMLInferenceHelpers.observation(
                for: rgb, side: side, poseCount: 1, poseIndex: 0,
                depth: validDepth, confidence: validConf, pose: nil, modelLabel: "Test"
            )
        }
    }
}
