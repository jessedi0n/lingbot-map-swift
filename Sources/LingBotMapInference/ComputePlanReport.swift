import CoreML
import Foundation
import LingBotMapCore

/// Per-stage compute device placement reported by Core ML's `MLComputePlan`.
public struct StageComputePlan: Sendable {
    public let stage: String
    public let neuralEngineOps: Int
    public let gpuOps: Int
    public let cpuOps: Int
    public let neuralEngineCost: Double
    public let gpuCost: Double
    public let cpuCost: Double

    public var summary: String {
        String(
            format: "%-20@  ANE %4d (%5.1f%%)  GPU %4d (%5.1f%%)  CPU %4d (%5.1f%%)",
            stage as NSString,
            neuralEngineOps, neuralEngineCost * 100,
            gpuOps, gpuCost * 100,
            cpuOps, cpuCost * 100
        )
    }
}

extension ReconstructionEngine {
    /// Inspects per-operation device placement for every model stage using `MLComputePlan`.
    /// Use this before committing to a Neural Engine or multifunction export.
    public func computePlan(side: Int = ModelInput.previewSide) async throws -> [StageComputePlan] {
        try await computePlan(size: FrameSize(square: side))
    }

    public func computePlan(size: FrameSize) async throws -> [StageComputePlan] {
        let stages = try ModelStage.load(from: models).activeStages(predictingCameraPose: predictsCameraPose)
        var results: [StageComputePlan] = []
        results.reserveCapacity(stages.count)

        for stage in stages {
            try Task.checkCancellation()
            guard let url = models.url(stage.name, extension: "mlmodelc") else {
                throw ReconstructionError.incompatibleModel(stage.name)
            }
            let configuration = MLModelConfiguration()
            configuration.computeUnits = effectiveComputeUnits(for: stage)
            configuration.functionName = try functionName(for: size)

            let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
            var aneOps = 0, gpuOps = 0, cpuOps = 0
            var aneCost = 0.0, gpuCost = 0.0, cpuCost = 0.0

            func record(device: MLComputeDevice?, cost: Double) {
                switch device {
                case .neuralEngine:
                    aneOps += 1
                    aneCost += cost
                case .gpu:
                    gpuOps += 1
                    gpuCost += cost
                case .cpu, .none:
                    cpuOps += 1
                    cpuCost += cost
                @unknown default:
                    cpuOps += 1
                    cpuCost += cost
                }
            }

            func walk(_ block: MLModelStructure.Program.Block) {
                for op in block.operations {
                    let usage = plan.deviceUsage(for: op)
                    let cost = plan.estimatedCost(of: op)?.weight ?? 0
                    record(device: usage?.preferred, cost: cost)
                    for subBlock in op.blocks { walk(subBlock) }
                }
            }

            switch plan.modelStructure {
            case .program(let program):
                let functionName = configuration.functionName ?? "main"
                if let function = program.functions[functionName] ?? program.functions.values.first {
                    walk(function.block)
                }
            case .neuralNetwork(let network):
                for layer in network.layers {
                    let usage = plan.deviceUsage(for: layer)
                    record(device: usage?.preferred, cost: 0)
                }
            case .pipeline, .unsupported:
                break
            @unknown default:
                break
            }

            results.append(StageComputePlan(
                stage: stage.name,
                neuralEngineOps: aneOps, gpuOps: gpuOps, cpuOps: cpuOps,
                neuralEngineCost: aneCost, gpuCost: gpuCost, cpuCost: cpuCost
            ))
        }
        return results
    }
}

@available(iOS 18.0, macOS 15.0, *)
extension StreamingReconstructionEngine {
    /// Inspects per-operation device placement for every streaming stage using `MLComputePlan`.
    public func computePlan() async throws -> [StageComputePlan] {
        let manifest = try StreamingManifest.load(from: models)
        let stages = manifest.activeStages(predictingCameraPose: predictsCameraPose)
        var results: [StageComputePlan] = []
        results.reserveCapacity(stages.count)

        for stage in stages {
            try Task.checkCancellation()
            guard let url = models.url(stage.name, extension: "mlmodelc") else {
                throw ReconstructionError.incompatibleModel(stage.name)
            }
            let configuration = MLModelConfiguration()
            if let functionName = manifest.functionName {
                configuration.functionName = functionName
            }
            if computeUnits == .cpuAndGPU, stage.usesNeuralEngine {
                configuration.computeUnits = .all
            } else {
                configuration.computeUnits = computeUnits
            }

            let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
            var aneOps = 0, gpuOps = 0, cpuOps = 0
            var aneCost = 0.0, gpuCost = 0.0, cpuCost = 0.0

            func record(device: MLComputeDevice?, cost: Double) {
                switch device {
                case .neuralEngine:
                    aneOps += 1
                    aneCost += cost
                case .gpu:
                    gpuOps += 1
                    gpuCost += cost
                case .cpu, .none:
                    cpuOps += 1
                    cpuCost += cost
                @unknown default:
                    cpuOps += 1
                    cpuCost += cost
                }
            }

            func walk(_ block: MLModelStructure.Program.Block) {
                for op in block.operations {
                    let usage = plan.deviceUsage(for: op)
                    let cost = plan.estimatedCost(of: op)?.weight ?? 0
                    record(device: usage?.preferred, cost: cost)
                    for subBlock in op.blocks { walk(subBlock) }
                }
            }

            switch plan.modelStructure {
            case .program(let program):
                let fn = configuration.functionName ?? "main"
                if let function = program.functions[fn] ?? program.functions.values.first {
                    walk(function.block)
                }
            case .neuralNetwork(let network):
                for layer in network.layers {
                    record(device: plan.deviceUsage(for: layer)?.preferred, cost: 0)
                }
            case .pipeline, .unsupported:
                break
            @unknown default:
                break
            }

            results.append(StageComputePlan(
                stage: stage.name,
                neuralEngineOps: aneOps, gpuOps: gpuOps, cpuOps: cpuOps,
                neuralEngineCost: aneCost, gpuCost: gpuCost, cpuCost: cpuCost
            ))
        }
        return results
    }
}
