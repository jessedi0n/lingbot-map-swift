import Foundation
import LingBotMapCore

/// One Core ML package of the split model, as listed in `ReconstructionStages.json`.
struct ModelStage: Decodable, Sendable {
    let name: String
    let inputs: [String]
    let outputs: [String]
    /// When `true`, Core ML can run this stage on the Neural Engine (`.all`) even when
    /// the engine defaults to `.cpuAndGPU` for 4-bit attention stages.
    let preferNeuralEngine: Bool?
    /// ImageTokens dimensions for the default and optional detail functions.
    let inputSize: FrameSize?
    let detailSize: FrameSize?
    /// A merged pack whose default function is the single-frame streaming entry point.
    let streamingDefault: Bool?

    private static let defaultNeuralEngineStages: Set<String> = ["ImageTokens", "DenseDepth"]

    var usesNeuralEngine: Bool {
        preferNeuralEngine ?? Self.defaultNeuralEngineStages.contains(name)
    }

    static func load(from models: ModelLocation) throws -> [Self] {
        guard let url = models.url("ReconstructionStages", extension: "json") else {
            throw ReconstructionError.missingModels
        }
        let stages = try JSONDecoder().decode([Self].self, from: Data(contentsOf: url))
        let hasCameraPose = stages.last?.name == "CameraPose"
        let depthStage = hasCameraPose ? stages.dropLast().last : stages.last
        guard stages.first?.name == "ImageTokens",
              stages.first?.inputSize?.isModelInput != false,
              stages.first?.detailSize?.isModelInput != false,
              depthStage?.name == "DenseDepth",
              stages.count(where: { $0.outputs.contains("tap") }) == 4 else {
            throw ReconstructionError.incompatibleModel("Reconstruction manifest")
        }
        return stages
    }
}

extension [ModelStage] {
    var cameraStage: ModelStage? { last?.name == "CameraPose" ? last : nil }
    var depthStage: ModelStage? { cameraStage != nil ? dropLast().last : last }
    var backboneStages: ArraySlice<ModelStage> { dropLast(cameraStage != nil ? 2 : 1) }

    func activeStages(predictingCameraPose: Bool) -> [ModelStage] {
        predictingCameraPose ? self : filter { $0.name != "CameraPose" }
    }
}

/// Where the compiled stages and `ReconstructionStages.json` are.
public enum ModelLocation: Sendable {
    /// The bundle root or its `LingBotMapV1` folder.
    case bundle(Bundle)
    /// A folder of compiled `.mlmodelc` stages.
    case directory(URL)

    func url(_ name: String, extension suffix: String) -> URL? {
        switch self {
        case .bundle(let bundle):
            return bundle.url(forResource: name, withExtension: suffix)
                ?? bundle.url(forResource: name, withExtension: suffix, subdirectory: "LingBotMapV1")
                ?? bundle.url(forResource: name, withExtension: suffix, subdirectory: "ReconstructionModels")
                ?? bundle.url(forResource: name, withExtension: suffix, subdirectory: "StreamingModels")
        case .directory(let directory):
            let url = directory.appending(path: "\(name).\(suffix)")
            return FileManager.default.fileExists(atPath: url.path(percentEncoded: false)) ? url : nil
        }
    }
}

extension FrameSize {
    var isModelInput: Bool {
        (14...8192).contains(width) && (14...8192).contains(height) && width % 14 == 0 && height % 14 == 0
    }
}
