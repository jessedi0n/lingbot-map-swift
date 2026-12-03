import CoreML
import Foundation
import LingBotMapInference

/// Developer settings read from launch arguments, such as `-computeUnits neuralEngine`.
enum LaunchOptions {
    static var computeUnits: MLComputeUnits {
        switch UserDefaults.standard.string(forKey: "computeUnits") {
        case "neuralEngine": .cpuAndNeuralEngine
        case "all": .all
        case "cpu": .cpuOnly
        default: .cpuAndGPU
        }
    }

    /// `-modelDirectory <folder>` loads compiled models from a folder in Documents instead of the app.
    static var models: ModelLocation {
        guard let folder = UserDefaults.standard.string(forKey: "modelDirectory") else { return .bundle(.main) }
        return .directory(URL.documentsDirectory.appending(path: folder))
    }

    /// `-streamingModelDirectory <folder>` loads single-frame `MLState` streaming stages from Documents;
    /// otherwise checks `models` (app bundle or `-modelDirectory`), then `Documents/StreamingModels`.
    static var streamingModels: ModelLocation {
        if let folder = UserDefaults.standard.string(forKey: "streamingModelDirectory") {
            return .directory(URL.documentsDirectory.appending(path: folder))
        }
        if StreamingReconstructionEngine.isAvailable(at: models) {
            return models
        }
        let documents = URL.documentsDirectory.appending(path: "StreamingModels")
        if StreamingReconstructionEngine.isAvailable(at: .directory(documents)) {
            return .directory(documents)
        }
        return models
    }
}
