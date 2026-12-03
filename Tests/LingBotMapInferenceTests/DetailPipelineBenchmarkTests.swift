import CoreML
import Foundation
import LingBotMapCore
import Testing
@testable import LingBotMapInference

/// Times the 392 px detail pass with and without window pipelining on a real recording and checks
/// that both produce identical observations. Needs compiled models, so it only runs when
/// `LINGBOT_BENCHMARK_MODELS` names a folder of `.mlmodelc` stages (for example the cache folder that
/// `lingbot-replay` prints) and `LINGBOT_BENCHMARK_RECORDING` names a `.lingbotscan` file:
///
///     LINGBOT_BENCHMARK_MODELS=… LINGBOT_BENCHMARK_RECORDING=… \
///         swift test -c release --filter DetailPipelineBenchmark
///
/// Set `LINGBOT_BENCHMARK_GPU=1` to run like the app (`.cpuAndGPU` with Neural Engine stages on `.all`),
/// and `LINGBOT_BENCHMARK_RUNS` to repeat each mode (default 2, alternating the order).
@Suite(.serialized) struct DetailPipelineBenchmark {
    static let environment = ProcessInfo.processInfo.environment
    static let isConfigured = environment["LINGBOT_BENCHMARK_MODELS"] != nil && environment["LINGBOT_BENCHMARK_RECORDING"] != nil

    @Test(.enabled(if: isConfigured)) func pipelinedDetailPassMatchesStageByStage() async throws {
        let models = ModelLocation.directory(URL(filePath: Self.environment["LINGBOT_BENCHMARK_MODELS"]!))
        let recording = try ScanRecording(data: Data(contentsOf: URL(filePath: Self.environment["LINGBOT_BENCHMARK_RECORDING"]!)))
        let computeUnits: MLComputeUnits = Self.environment["LINGBOT_BENCHMARK_GPU"] == "1" ? .cpuAndGPU : .all
        let runs = Int(Self.environment["LINGBOT_BENCHMARK_RUNS"] ?? "") ?? 2
        let windows = FrameWindows.disjoint(recording.detail).map { $0.map(\.rgb) }
        print("Detail benchmark: \(windows.count) windows, computeUnits \(computeUnits == .all ? "all" : "cpuAndGPU")")

        let batched = ReconstructionEngine(models: models, computeUnits: computeUnits, pipelinesWindows: false)
        let pipelined = ReconstructionEngine(models: models, computeUnits: computeUnits, pipelinesWindows: true)
        // Load and compile every stage once, outside the timed runs.
        _ = try await batched.observe(windows: Array(windows.prefix(2)), side: ModelInput.detailSide)
        _ = try await pipelined.observe(windows: Array(windows.prefix(2)), side: ModelInput.detailSide)

        var reference: [[DepthObservation]]?
        for run in 0..<runs {
            for usesPipeline in run.isMultiple(of: 2) ? [false, true] : [true, false] {
                let started = ContinuousClock.now
                let observations: [[DepthObservation]]
                var stageTimes: [String: Duration] = [:]
                if usesPipeline {
                    let collector = WindowCollector()
                    try await pipelined.observe(windows: windows, side: ModelInput.detailSide) { index, window in
                        await collector.add(index, window)
                    }
                    observations = await collector.windows(count: windows.count)
                    stageTimes = await pipelined.lastMetrics?.stages ?? [:]
                } else {
                    // Two windows per call, like the scanner and `lingbot-replay` before pipelining.
                    var all: [[DepthObservation]] = []
                    for start in stride(from: 0, to: windows.count, by: 2) {
                        let batch = Array(windows[start..<min(start + 2, windows.count)])
                        all += try await batched.observe(windows: batch, side: ModelInput.detailSide)
                        for (stage, time) in await batched.lastMetrics?.stages ?? [:] { stageTimes[stage, default: .zero] += time }
                    }
                    observations = all
                }
                let elapsed = started.duration(to: .now)
                let stages = stageTimes.sorted { $0.value > $1.value }
                    .map { "\($0.key) \(String(format: "%.2f", seconds($0.value))) s" }
                    .joined(separator: ", ")
                print(String(format: "Detail run %d %@: %.2f s (stage sum %.2f s: %@), thermal %@",
                             run, usesPipeline ? "pipelined" : "2-window batches", seconds(elapsed),
                             seconds(stageTimes.values.reduce(.zero, +)), stages,
                             "\(ProcessInfo.processInfo.thermalState.rawValue)"))
                if let reference {
                    #expect(identical(reference, observations))
                } else {
                    reference = observations
                }
            }
        }
    }

    private func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    private func identical(_ lhs: [[DepthObservation]], _ rhs: [[DepthObservation]]) -> Bool {
        guard lhs.count == rhs.count else { return false }
        for (left, right) in zip(lhs.joined(), rhs.joined()) {
            guard left.depth == right.depth, left.confidence == right.confidence,
                  left.translation == right.translation, left.rotation == right.rotation,
                  left.fieldOfView == right.fieldOfView else { return false }
        }
        return lhs.joined().count == rhs.joined().count
    }
}

private actor WindowCollector {
    private var collected: [Int: [DepthObservation]] = [:]
    private var order: [Int] = []

    func add(_ index: Int, _ window: [DepthObservation]) {
        collected[index] = window
        order.append(index)
    }

    func windows(count: Int) -> [[DepthObservation]] {
        precondition(order == Array(0..<count), "windows delivered out of order: \(order)")
        return (0..<count).map { collected[$0] ?? [] }
    }
}
