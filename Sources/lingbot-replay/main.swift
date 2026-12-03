// Replays a recorded scan on a Mac through inference and fusion, and reports
// timing, registration diagnostics, and the fused point cloud.
//
//     swift run -c release lingbot-replay Scan.lingbotscan --models Examples/Scanner/App/LingBotMapV1
import CoreML
import Foundation
import LingBotMapCapture
import LingBotMapCore
import LingBotMapInference

struct Options {
    var recording: URL?
    var models: URL
    var output: URL?
    var objOutput: URL?
    var usdzOutput: URL?
    var splatOutput: URL?
    var gaussianPLYOutput: URL?
    var groundTruth: URL?
    var computeUnits = MLComputeUnits.all
    var skipDetail = false
    var overlappingDetail = false
    var disjointPreview = false
    var mesh = false
    var refineDepth = false
    var depthRefinement: DepthRefinementOptions? { refineDepth ? .init() : nil }
    var liveMesh = false
    var computePlan = false
    var streaming = false
    var prepare = false
    var compareTSDF = false
    var loopClosure = false
    var voxelSizes: [Float] = []
    var simplifyError: Float = 0.002
    /// Simulates the phone's live preview scheduling when set.
    var realtime: RealtimePreview?
    /// More simulations of the live preview, each `policy,interval,window,first window,gap`.
    var realtimeConfigs: [RealtimePreview] = []

    init(_ arguments: [String]) throws {
        var arguments = arguments.dropFirst()
        var recording: URL?
        var models: URL?
        while let argument = arguments.popFirst() {
            switch argument {
            case "--models": models = arguments.popFirst().map { URL(filePath: $0) }
            case "--output": output = arguments.popFirst().map { URL(filePath: $0) }
            case "--obj": objOutput = arguments.popFirst().map { URL(filePath: $0) }
            case "--usdz": usdzOutput = arguments.popFirst().map { URL(filePath: $0) }
            case "--splat": splatOutput = arguments.popFirst().map { URL(filePath: $0) }
            case "--gs-ply": gaussianPLYOutput = arguments.popFirst().map { URL(filePath: $0) }
            case "--ground-truth": groundTruth = arguments.popFirst().map { URL(filePath: $0) }
            case "--gpu": computeUnits = .cpuAndGPU
            case "--preview-only": skipDetail = true
            case "--overlapping": overlappingDetail = true
            case "--disjoint-preview": disjointPreview = true
            case "--mesh": mesh = true
            case "--refine-depth":
                refineDepth = true
                mesh = true
            case "--live-mesh": liveMesh = true
            case "--compute-plan": computePlan = true
            case "--streaming": streaming = true
            case "--prepare": prepare = true
            case "--compare-tsdf": compareTSDF = true
            case "--loop-closure": loopClosure = true
            case "--simplify": simplifyError = arguments.popFirst().flatMap(Float.init) ?? simplifyError
            case "--realtime": realtime = realtime ?? RealtimePreview()
            case "--view-interval":
                realtime = realtime ?? RealtimePreview()
                realtime?.viewInterval = arguments.popFirst().flatMap(Double.init) ?? 0.33
            case "--window-time":
                realtime = realtime ?? RealtimePreview()
                realtime?.windowTime = arguments.popFirst().flatMap(Double.init) ?? 1.03
            case "--first-window-time":
                realtime = realtime ?? RealtimePreview()
                realtime?.firstWindowTime = arguments.popFirst().flatMap(Double.init)
            case "--live-gap":
                realtime = realtime ?? RealtimePreview()
                realtime?.maximumGap = arguments.popFirst().flatMap(Int.init) ?? FrameWindows.defaultMaximumLiveGap
            case "--live-policy":
                realtime = realtime ?? RealtimePreview()
                guard let policy = arguments.popFirst().flatMap(RealtimePreview.Policy.init) else {
                    throw ValidationError("--live-policy takes current or newest-first")
                }
                realtime?.policy = policy
            case "--realtime-config":
                let fields = (arguments.popFirst() ?? "").split(separator: ",").map(String.init)
                guard fields.count == 5, let policy = RealtimePreview.Policy(rawValue: fields[0]),
                      let interval = Double(fields[1]), let window = Double(fields[2]),
                      let first = Double(fields[3]), let gap = Int(fields[4]) else {
                    throw ValidationError("--realtime-config takes policy,interval,window,first window,gap")
                }
                var config = RealtimePreview()
                config.policy = policy
                config.viewInterval = interval
                config.windowTime = window
                config.firstWindowTime = first
                config.maximumGap = gap
                config.sharesImages = policy != .newestFirst
                realtimeConfigs.append(config)
            case "--no-shared-images":
                realtime = realtime ?? RealtimePreview()
                realtime?.sharesImages = false
            case "--voxel": voxelSizes += arguments.popFirst().flatMap(Float.init).map { [$0] } ?? []
            default:
                if argument.hasPrefix("-") {
                    throw ValidationError("Unknown option: \(argument)")
                }
                recording = URL(filePath: argument)
            }
        }
        guard let models, computePlan || recording != nil else {
            throw ValidationError("Usage: lingbot-replay <scan.lingbotscan> --models <LingBotMapV1> [--output scan.ply] [--splat scan.splat] [--gs-ply scan-gs.ply] [--ground-truth scan.depth] [--gpu] [--preview-only] [--overlapping] [--disjoint-preview] [--mesh] [--refine-depth] [--live-mesh] [--compute-plan] [--streaming] [--loop-closure] [--voxel <meters>] [--obj scan.obj] [--usdz scan.usdz] [--simplify <meters, 0 disables>] [--realtime [--view-interval <s>] [--window-time <s>] [--first-window-time <s>] [--live-gap <views>] [--live-policy current|newest-first] [--no-shared-images]] [--realtime-config <policy,interval,window,first window,gap>]...")
        }
        self.recording = recording
        self.models = models
    }
}

struct ValidationError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

/// Compiles the `.mlpackage` stages once into the user's cache folder.
func compiledModels(in directory: URL, manifestName: String = "ReconstructionStages.json") async throws -> URL {
    let fm = FileManager.default
    // A stable name per models folder. Swift's hashValue changes between runs.
    let key = directory.standardizedFileURL.path().utf8.reduce(UInt64(14_695_981_039_346_656_037)) { ($0 ^ UInt64($1)) &* 1_099_511_628_211 }
    let cache = URL.cachesDirectory.appending(path: "lingbot-replay/\(String(key, radix: 16))")
    try fm.createDirectory(at: cache, withIntermediateDirectories: true)
    let manifest = directory.appending(path: manifestName)
    try? fm.removeItem(at: cache.appending(path: manifest.lastPathComponent))
    try fm.copyItem(at: manifest, to: cache.appending(path: manifest.lastPathComponent))
    // Keep companion manifest synced when a bundle provides both streaming and detail functions.
    for other in ["ReconstructionStages.json", "StreamingStages.json"] where other != manifestName {
        let src = directory.appending(path: other)
        let dst = cache.appending(path: other)
        try? fm.removeItem(at: dst)
        if fm.fileExists(atPath: src.path(percentEncoded: false)) {
            try fm.copyItem(at: src, to: dst)
        }
    }
    let packages = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.contentModificationDateKey])
        .filter { $0.pathExtension == "mlpackage" }
    let expectedCompiled = Set(packages.map { $0.deletingPathExtension().lastPathComponent + ".mlmodelc" })
    // Remove stale stages if the directory switched between 31-stage and 11-stage layouts.
    for existing in (try? fm.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil)) ?? []
    where existing.pathExtension == "mlmodelc" && !expectedCompiled.contains(existing.lastPathComponent) {
        try? fm.removeItem(at: existing)
    }
    for package in packages {
        let target = cache.appending(path: package.deletingPathExtension().lastPathComponent + ".mlmodelc")
        if fm.fileExists(atPath: target.path(percentEncoded: false)) {
            let srcDate = (try? package.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let dstDate = (try? target.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            if dstDate >= srcDate { continue }
            try? fm.removeItem(at: target)
        }
        print("Compiling \(package.lastPathComponent)")
        let compiled = try await MLModel.compileModel(at: package)
        try fm.moveItem(at: compiled, to: target)
    }
    return cache
}

func report(_ title: String, _ diagnostics: FusionDiagnostics) {
    func percent(_ value: Float?) -> String { value.map { String(format: "%.1f%%", $0 * 100) } ?? "–" }
    print("\n\(title): \(diagnostics.estimates.count) estimates, \(diagnostics.deferredWindows) windows deferred")
    print("  median anchor error \(percent(diagnostics.medianAnchorError)), median overlap disagreement \(percent(diagnostics.medianOverlapError))")
    for estimate in diagnostics.estimates {
        print(String(format: "  view %2d  window %2d  scale %6.3f  shift %+6.3f  anchors %4d  anchor err %@  overlap %@%@",
                     estimate.frameID, estimate.window, estimate.scale, estimate.shift, estimate.anchorCount,
                     percent(estimate.anchorError), percent(estimate.overlapError), estimate.isAnchored ? "" : "  (relative)"))
    }
}

/// With ground truth, each accepted loop is also aligned on the two views' LiDAR depth, which measures
/// the real drift between them independently of the ARKit poses that place the LiDAR points.
func reportLoopClosure(_ fusion: ScanFusion, frames: [ScanFrame] = [], truth: GroundTruthDepth? = nil) async {
    let trajectory = await fusion.mappedFrameIDs.sorted()
    let started = ContinuousClock.now
    let report = await fusion.closeLoops()
    print("Loop closure: \(report.candidatesChecked) candidates checked, \(report.acceptedLoops.count) accepted, "
          + "\(report.unconfirmedLoops.count) verified but unconfirmed in \(started.duration(to: .now))")
    let framesByID = Dictionary(frames.enumerated().map { ($1.id, ($0, $1)) }, uniquingKeysWith: { first, _ in first })
    for (loop, status) in report.acceptedLoops.map({ ($0, "accepted") }) + report.unconfirmedLoops.map({ ($0, "unconfirmed") }) {
        print(String(format: "  views %d and %d (%@): %d inliers, median error %.3f m, similarity %.3f, depth scale %.3f",
                     loop.fromIndex, loop.toIndex, status, loop.inlierCount, loop.medianError, loop.visualSimilarity, loop.depthScale))
        guard let truth, trajectory.indices.contains(loop.fromIndex), trajectory.indices.contains(loop.toIndex),
              let (fromIndex, from) = framesByID[trajectory[loop.fromIndex]],
              let (toIndex, to) = framesByID[trajectory[loop.toIndex]] else { continue }
        if let errors = LoopClosureGroundTruth.errors(of: loop, from: from, to: to, truth: truth,
                                                       fromTruthIndex: fromIndex, toTruthIndex: toIndex) {
            print(String(format: "    vs LiDAR alignment (depth scale %.3f): constraint off by %.3f m / %.2f deg, ARKit poses off by %.3f m / %.2f deg",
                         errors.depthScale, errors.constraint.meters, errors.constraint.degrees,
                         errors.tracked.meters, errors.tracked.degrees))
        } else {
            print("    LiDAR depth does not verify this pair")
        }
    }
    if let graph = report.poseGraph {
        print(String(format: "  max correction %.3f m / %.2f deg, residual %.6g -> %.6g (%d steps)",
                     graph.maxTranslationCorrection, graph.maxRotationCorrectionDegrees,
                     graph.initialResidual, graph.finalResidual, graph.iterations))
    } else {
        print("  no pose update")
    }
}

let options: Options
do {
    options = try Options(CommandLine.arguments)
} catch {
    print(error)
    exit(2)
}

if options.streaming {
    guard let recordingURL = options.recording else { exit(0) }
    let recording = try ScanRecording(data: Data(contentsOf: recordingURL))
    let compiled = try await compiledModels(in: options.models, manifestName: "StreamingStages.json")
    let streamEngine = StreamingReconstructionEngine(models: .directory(compiled), computeUnits: options.computeUnits)
    if options.prepare {
        let prep = try await streamEngine.prepare()
        print("Streaming prepare: \(prep.summary) (total \(prep.total))")
    } else {
        let preloadStart = ContinuousClock.now
        try await streamEngine.preload()
        print("Streaming preload: \(preloadStart.duration(to: .now))")
    }
    let size = try await streamEngine.inputSize()
    let views = try FrameSampler.replayFrames(recording.preview, alternate: recording.detail, size: size)
    print("\(views.count) views @ \(size) (streaming single-frame MLState)")
    let streamStart = ContinuousClock.now
    var observations: [DepthObservation] = []
    observations.reserveCapacity(views.count)
    for (index, view) in views.enumerated() {
        let obs = try await streamEngine.observe(frame: view.rgb)
        observations.append(obs)
        if index < 3 || index == views.count - 1 {
            print("Stream frame \(view.id): \(await streamEngine.lastMetrics?.summary ?? "")")
        }
    }
    let totalDuration = streamStart.duration(to: .now)
    let seconds = Double(totalDuration.components.seconds) + Double(totalDuration.components.attoseconds) / 1e18
    let msPerFrame = seconds * 1000 / Double(max(views.count, 1))
    print(String(format: "Streaming %d frames in %.2f s (%.1f ms/frame, %.2f fps)", views.count, seconds, msPerFrame, Double(views.count) / max(seconds, 1e-6)))

    // Fuse into ScanFusion in 3-view groups for diagnostic parity with the windowed engine.
    let fusion = ScanFusion()
    let obsByID = Dictionary(uniqueKeysWithValues: zip(views.map(\.id), observations))
    for window in FrameWindows.disjoint(views) {
        let depths = window.compactMap { obsByID[$0.id] }
        guard depths.count == window.count else { continue }
        try? await fusion.register(frames: window, depth: depths)
    }
    let truthURL = options.groundTruth ?? {
        let url = recordingURL.deletingPathExtension().appendingPathExtension("depth")
        return FileManager.default.fileExists(atPath: url.path(percentEncoded: false)) ? url : nil
    }()
    let groundTruth = try truthURL.map { try GroundTruth(url: $0) }
    let truth = groundTruth.map { $0.points(views: recording.detail) }
    report("Streaming registration", await fusion.diagnostics())
    if options.loopClosure { await reportLoopClosure(fusion, frames: views, truth: groundTruth?.aligned(to: views, reference: recording.detail)) }
    let cloud = try await fusion.refine()
    report("Streaming after refinement", await fusion.diagnostics())
    if let truth, let groundTruth {
        print("Streaming \(SurfaceComparison(reconstruction: cloud.points.map(\.position), truth: truth).summary)")
        print("Streaming \(DepthComparison(await fusion.diagnostics(includeDepth: true), truth: groundTruth, views: views, reference: recording.detail).summary)")
    }
    print("\n\(cloud.points.count) points")
    if options.mesh {
        let meshStarted = ContinuousClock.now
        let (mesh, depthTime) = try await fusion.meshWithTiming(
            voxelSize: options.voxelSizes.first, depthRefinement: options.depthRefinement
        )
        print("Streaming mesh: \(mesh.positions.count) vertices, \(mesh.triangleCount) triangles in \(meshStarted.duration(to: .now))")
        if let depthTime { print("  Depth refinement: \(depthTime)") }
        if let truth {
            print("Streaming mesh \(SurfaceComparison(reconstruction: mesh.positions, truth: truth).summary)")
        }
    }
    if let output = options.output {
        try cloud.plyData().write(to: output)
        print("Wrote \(output.path(percentEncoded: false))")
    }
    exit(0)
}

let compiledDir = try await compiledModels(in: options.models)
let hasStreaming = StreamingReconstructionEngine.isAvailable(at: .directory(compiledDir))
let engine = ReconstructionEngine(models: .directory(compiledDir), computeUnits: options.computeUnits)

if options.computePlan {
    let cuLabel = options.computeUnits == .cpuAndGPU ? "cpuAndGPU" : "all"
    if hasStreaming {
        let streamEngine = StreamingReconstructionEngine(models: .directory(compiledDir), computeUnits: options.computeUnits)
        let size = try await streamEngine.inputSize()
        print("\nMLComputePlan (streaming \(size), computeUnits=\(cuLabel)):")
        for stage in try await streamEngine.computePlan() {
            print("  \(stage.summary)")
        }
        if !options.skipDetail {
            let size = try await engine.detailSize()
            print("\nMLComputePlan (detail \(size), computeUnits=\(cuLabel)):")
            for stage in try await engine.computePlan(size: size) {
                print("  \(stage.summary)")
            }
        }
    } else {
        let previewSize = try await engine.previewSize()
        let detailSize = options.skipDetail ? previewSize : try await engine.detailSize()
        let sizes = previewSize == detailSize ? [previewSize] : [previewSize, detailSize]
        for size in sizes {
            print("\nMLComputePlan (\(size), computeUnits=\(cuLabel)):")
            for stage in try await engine.computePlan(size: size) {
                print("  \(stage.summary)")
            }
        }
    }
    if options.recording == nil { exit(0) }
}

guard let recordingURL = options.recording else { exit(0) }
let recording = try ScanRecording(data: Data(contentsOf: recordingURL))
// A .depth file next to the recording is used automatically.
let truthURL = options.groundTruth ?? {
    let url = recordingURL.deletingPathExtension().appendingPathExtension("depth")
    return FileManager.default.fileExists(atPath: url.path(percentEncoded: false)) ? url : nil
}()
let groundTruth = try truthURL.map { try GroundTruth(url: $0) }
let truth = groundTruth.map { $0.points(views: recording.detail) }

func evaluate(_ title: String, _ cloud: PointCloud, _ fusion: ScanFusion, views: [ScanFrame]) async {
    guard let truth, let groundTruth else { return }
    print("\(title) \(SurfaceComparison(reconstruction: cloud.points.map(\.position), truth: truth).summary)")
    print("\(title) \(DepthComparison(await fusion.diagnostics(includeDepth: true), truth: groundTruth, views: views, reference: recording.detail).summary)")
}
print("\(recording.preview.count) views")

// Live preview: stream one frame at a time when available, otherwise run three-view windows.
let preview = ScanFusion()
let realtimeRuns = (options.realtime.map { [$0] } ?? []) + options.realtimeConfigs
let streamEngine = hasStreaming && realtimeRuns.isEmpty && !options.disjointPreview
    ? StreamingReconstructionEngine(models: .directory(compiledDir), computeUnits: options.computeUnits) : nil
let previewSize = if let streamEngine { try await streamEngine.inputSize() } else { try await engine.previewSize() }
let previewFrames = try FrameSampler.replayFrames(recording.preview, alternate: recording.detail, size: previewSize)
let previewWindows = options.disjointPreview ? FrameWindows.disjoint(previewFrames) : FrameWindows.covering(previewFrames)
let previewStarted = ContinuousClock.now
/// Model output per window, so the realtime simulations reuse windows they share with the full preview.
var previewDepth: [[Int]: [DepthObservation]] = [:]
@MainActor func observePreview(_ window: [ScanFrame]) async throws -> [DepthObservation] {
    if let depth = previewDepth[window.map(\.id)] { return depth }
    let depth = try await engine.observe(frames: window.map(\.rgb))
    if !realtimeRuns.isEmpty { previewDepth[window.map(\.id)] = depth }
    return depth
}
if let streamEngine {
    if options.prepare {
        let prep = try await streamEngine.prepare()
        print("Streaming prepare: \(prep.summary) (total \(prep.total))")
    }
    var streamed: [DepthObservation] = []
    streamed.reserveCapacity(previewFrames.count)
    for (index, view) in previewFrames.enumerated() {
        let obs = try await streamEngine.observe(frame: view.rgb)
        streamed.append(obs)
        if index < 3 || index == previewFrames.count - 1 {
            print("Stream frame \(view.id): \(await streamEngine.lastMetrics?.summary ?? "")")
        }
    }
    await streamEngine.releaseModels()
    let obsByID = Dictionary(uniqueKeysWithValues: zip(previewFrames.map(\.id), streamed))
    for window in FrameWindows.disjoint(previewFrames) {
        let depths = window.compactMap { obsByID[$0.id] }
        guard depths.count == window.count else { continue }
        do {
            _ = try await preview.add(frames: window, depth: depths)
            if options.liveMesh {
                let started = ContinuousClock.now
                let mesh = try await preview.liveMesh()
                print("  live mesh: \(mesh.triangleCount) triangles in \(started.duration(to: .now))")
            }
        } catch {
            print("  deferred: \(error.localizedDescription)")
        }
    }
    print("Preview streamed \(previewFrames.count) frames in \(previewStarted.duration(to: .now))")
} else {
    for window in previewWindows {
        let depth = try await observePreview(window)
        print("Preview window \(window.map(\.id)): \(await engine.lastMetrics?.summary ?? "")")
        do {
            _ = try await preview.add(frames: window, depth: depth)
            if options.liveMesh {
                let started = ContinuousClock.now
                let mesh = try await preview.liveMesh()
                print("  live mesh: \(mesh.triangleCount) triangles in \(started.duration(to: .now))")
            }
        } catch {
            print("  deferred: \(error.localizedDescription)")
        }
    }
    print("Preview windows \(previewWindows.count) in \(previewStarted.duration(to: .now))")
}
// Every window, in order, is the complete preview the live one should match.
let reference = realtimeRuns.isEmpty ? Mesh() : try await preview.liveMesh()
for realtime in realtimeRuns {
    let result = try await realtime.run(previewFrames, depth: observePreview)
    // The complete preview of the views up to the newest one the live preview reached: anything
    // missing there is a hole in an area the user already scanned.
    let newest = result.windows.joined().max() ?? 0
    let scanned = ScanFusion()
    for window in FrameWindows.covering(Array(previewFrames.prefix(newest + 1))) {
        _ = try? await scanned.add(frames: window, depth: try await observePreview(window))
    }
    let scannedReference = try await scanned.liveMesh()
    func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }
    func percentile(_ values: [Double], _ share: Double) -> Double {
        values.isEmpty ? 0 : values[min(values.count - 1, Int(Double(values.count) * share))]
    }
    let meshTimes = result.meshTimes.map(seconds)
    let thresholds: [Float] = [0.05, 0.1, 0.2]
    func shares(_ values: [Float]) -> String {
        zip(values, thresholds).map { String(format: "%.0f%% within %.0f cm", 100 * $0, 100 * $1) }.joined(separator: ", ")
    }
    print(String(format: "\nRealtime preview (%@, view every %.2f s, window %.2f s, first window %.2f s, gap ≤ %d, %@):",
                 realtime.policy.rawValue, realtime.viewInterval, realtime.windowTime,
                 realtime.firstWindowTime ?? realtime.windowTime, realtime.maximumGap,
                 realtime.sharesImages ? "shared images" : "window images only"))
    print("  windows: " + result.windows.map { "\($0)" }.joined(separator: " "))
    print(String(format: "  %d windows, %d of %d views mapped at stop, %d windows deferred",
                 result.windows.count, result.mappedViews, previewFrames.count, result.deferredWindows))
    print(String(format: "  delay from capture to preview: median %.2f s, 90th percentile %.2f s, max %.2f s",
                 percentile(result.delays, 0.5), percentile(result.delays, 0.9), result.delays.last ?? 0))
    print(String(format: "  live mesh: %d triangles (complete preview %d)", result.mesh.triangleCount, reference.triangleCount))
    print("  complete preview covered: " + shares(coverage(of: reference.positions, by: result.mesh.positions, within: thresholds)))
    print("  complete preview up to view \(newest) covered: "
          + shares(coverage(of: scannedReference.positions, by: result.mesh.positions, within: thresholds)))
    print("  live mesh on the complete preview: "
          + shares(coverage(of: result.mesh.positions, by: reference.positions, within: thresholds)))
    if let diagnostics = result.diagnostics { report("Realtime registration", diagnostics) }
    print(String(format: "  live mesh time median %.1f ms, max %.1f ms",
                 1000 * percentile(meshTimes.sorted(), 0.5), 1000 * (meshTimes.max() ?? 0)))
}
report("Preview registration", await preview.diagnostics())
if options.loopClosure, options.skipDetail { await reportLoopClosure(preview, frames: previewFrames, truth: groundTruth?.aligned(to: previewFrames, reference: recording.detail)) }
var cloud = try await preview.refine()
report("Preview after refinement", await preview.diagnostics())
await evaluate("Preview", cloud, preview, views: previewFrames)

if !options.skipDetail {
    let detail = ScanFusion()
    let detailSize = try await engine.detailSize()
    let detailFrames = try FrameSampler.replayFrames(recording.detail, alternate: recording.preview, size: detailSize)
    let windows = options.overlappingDetail ? FrameWindows.covering(detailFrames) : FrameWindows.disjoint(detailFrames)
    let started = ContinuousClock.now
    var pendingRegistration: Task<Void, Error>?
    defer { pendingRegistration?.cancel() }
    for start in stride(from: 0, to: windows.count, by: 2) {
        let batch = Array(windows[start..<min(start + 2, windows.count)])
        let depth = try await engine.observe(windows: batch.map { $0.map(\.rgb) }, size: detailSize)
        print("Detail batch: \(await engine.lastMetrics?.summary ?? "")")
        try await pendingRegistration?.value
        pendingRegistration = Task {
            for (frames, depth) in zip(batch, depth) { try await detail.register(frames: frames, depth: depth) }
        }
    }
    try await pendingRegistration?.value
    if options.loopClosure { await reportLoopClosure(detail, frames: detailFrames, truth: groundTruth?.aligned(to: detailFrames, reference: recording.detail)) }
    cloud = try await detail.refine()
    print("Detail pass \(started.duration(to: .now))")
    report("Detail after refinement", await detail.diagnostics())
    await evaluate("Detail", cloud, detail, views: detailFrames)
    for voxelSize in options.mesh ? (options.voxelSizes.isEmpty ? [nil] : options.voxelSizes.map(Optional.some)) : [] {
        let meshStarted = ContinuousClock.now
        let (mesh, depthTime) = try await detail.meshWithTiming(
            voxelSize: voxelSize, depthRefinement: options.depthRefinement
        )
        let label = voxelSize.map { String(format: "%.1f cm", $0 * 100) } ?? "default"
        let backend = TSDFBackend.isMetalAvailable ? "Metal" : "CPU"
        print("Mesh \(label) (\(backend) TSDF): \(mesh.positions.count) vertices, \(mesh.triangleCount) triangles in \(meshStarted.duration(to: .now))")
        if let depthTime { print("  Depth refinement: \(depthTime)") }
        if options.compareTSDF {
            let cpuStarted = ContinuousClock.now
            let (cpuMesh, cpuDepthTime) = try await detail.meshWithTiming(
                voxelSize: voxelSize, backend: .cpu, depthRefinement: options.depthRefinement
            )
            print("Mesh \(label) (CPU TSDF): \(cpuMesh.positions.count) vertices, \(cpuMesh.triangleCount) triangles in \(cpuStarted.duration(to: .now))")
            if let cpuDepthTime { print("  Depth refinement: \(cpuDepthTime)") }
        }
        if let truth {
            print("Mesh \(label) \(SurfaceComparison(reconstruction: mesh.positions, truth: truth).summary)")
        }
        if let output = options.output {
            let url = output.deletingPathExtension().appendingPathExtension("mesh.ply")
            try mesh.plyData().write(to: url)
            print("Wrote \(url.path(percentEncoded: false))")
        }
    }
    if options.objOutput != nil || options.usdzOutput != nil {
        if options.simplifyError > 0 {
            // Measured separately so the simplification time and deviation can be reported on their own.
            let full = try await detail.mesh(voxelSize: options.voxelSizes.first)
            let simplifyStarted = ContinuousClock.now
            let simplified = full.simplified(maxError: options.simplifyError)
            let simplifyTime = simplifyStarted.duration(to: .now)
            print(String(format: "Simplified (max error %.1f mm): %d -> %d triangles (%.1f%%), %d -> %d vertices in ",
                         options.simplifyError * 1000, full.triangleCount, simplified.triangleCount,
                         100 * Double(simplified.triangleCount) / Double(max(full.triangleCount, 1)),
                         full.positions.count, simplified.positions.count) + "\(simplifyTime)")
            print("  " + MeshDeviation(original: full, simplified: simplified).summary)
        }
        let atlasStarted = ContinuousClock.now
        let textured = try await detail.texturedMesh(voxelSize: options.voxelSizes.first, simplifyError: options.simplifyError)
        print(String(format: "Texture atlas (%d×%d): %d triangles, %.0f texels/m, ",
                     textured.textureWidth, textured.textureHeight, textured.mesh.triangleCount, texelDensity(textured))
              + "mesh + simplify + atlas in \(atlasStarted.duration(to: .now))")
        func megabytes(_ url: URL) -> String {
            let size = (try? FileManager.default.attributesOfItem(atPath: url.path(percentEncoded: false))[.size] as? Int) ?? 0
            return String(format: "%.1f MB", Double(size) / 1_000_000)
        }
        if let objOutput = options.objOutput {
            let objStarted = ContinuousClock.now
            try textured.writeOBJ(to: objOutput)
            print("Textured OBJ written in \(objStarted.duration(to: .now)) (\(megabytes(objOutput))) -> \(objOutput.path(percentEncoded: false))")
        }
        if let usdzOutput = options.usdzOutput {
            let usdzStarted = ContinuousClock.now
            try textured.writeUSDZ(to: usdzOutput)
            print("Textured USDZ written in \(usdzStarted.duration(to: .now)) (\(megabytes(usdzOutput))) -> \(usdzOutput.path(percentEncoded: false))")
        }
    }
    if options.splatOutput != nil || options.gaussianPLYOutput != nil {
        let splatStarted = ContinuousClock.now
        let splats = try await detail.gaussianSplats(voxelSize: options.voxelSizes.first ?? 0.015)
        print("Gaussian splats: \(splats.count) in \(splatStarted.duration(to: .now))")
        func megabytes(_ data: Data) -> String { String(format: "%.1f MB", Double(data.count) / 1_000_000) }
        if let splatOutput = options.splatOutput {
            let data = splats.splatData()
            try data.write(to: splatOutput)
            print("Wrote \(splatOutput.path(percentEncoded: false)) (\(megabytes(data)))")
        }
        if let gaussianPLYOutput = options.gaussianPLYOutput {
            let data = splats.plyData()
            try data.write(to: gaussianPLYOutput)
            print("Wrote \(gaussianPLYOutput.path(percentEncoded: false)) (\(megabytes(data)))")
        }
    }
}

print("\n\(cloud.points.count) points")
if let output = options.output {
    try cloud.plyData().write(to: output)
    print("Wrote \(output.path(percentEncoded: false))")
}
