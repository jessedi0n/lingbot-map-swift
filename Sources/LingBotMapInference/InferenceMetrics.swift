import Foundation
import LingBotMapCore

/// Timing and memory of one `ReconstructionEngine.observe` call.
public struct InferenceMetrics: Sendable {
    public var size = FrameSize(square: 0)
    public var side: Int {
        get { size.width }
        set { size = FrameSize(square: newValue) }
    }

    public var windows = 0
    /// Time spent loading models, including Neural Engine compilation.
    public var loading = Duration.zero
    /// Time spent in predictions, per stage name. When windows are pipelined, stages of different
    /// windows overlap, so the sum can exceed `elapsed`.
    public var stages: [String: Duration] = [:]
    /// Wall-clock time of the call when windows were pipelined.
    public var elapsed: Duration?
    /// Memory still available to the app when the call finished, in bytes.
    public var availableMemory = 0
    /// Thermal state of the device when the call finished.
    public var thermalState: ProcessInfo.ThermalState = .nominal

    public var prediction: Duration { stages.values.reduce(.zero, +) }

    public var summary: String {
        let slowest = stages.sorted { $0.value > $1.value }.prefix(4)
            .map { "\($0.key) \($0.value.formatted(.units(allowed: [.milliseconds])))" }
            .joined(separator: ", ")
        let wall = elapsed.map { ", pipelined in \($0.formatted(.units(allowed: [.milliseconds])))" } ?? ""
        let dimensions = size.isSquare ? "\(size.width) px" : size.description
        return "\(dimensions) × \(windows): loading \(loading.formatted(.units(allowed: [.milliseconds]))), "
            + "prediction \(prediction.formatted(.units(allowed: [.milliseconds]))) (\(slowest))\(wall), "
            + "\(availableMemory / 1_048_576) MB free, thermal \(Self.thermalName(thermalState))"
    }

    private static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}

/// Timing of one engine `prepare()` call (loading stages plus one-shot Core ML / Metal graph warm-up).
public struct PreparationMetrics: Sendable, Equatable {
    /// Time spent loading models into Core ML.
    public var loading = Duration.zero
    /// Time spent running the dummy warm-up pass that compiles execution graphs ahead of the first real frame.
    public var warmUp = Duration.zero

    public init(loading: Duration = .zero, warmUp: Duration = .zero) {
        self.loading = loading
        self.warmUp = warmUp
    }

    public var total: Duration { loading + warmUp }

    public var summary: String {
        "loading \(loading.formatted(.units(allowed: [.milliseconds]))), "
            + "warm-up \(warmUp.formatted(.units(allowed: [.milliseconds])))"
    }
}
