import Foundation
import LingBotMapCore
import simd

/// Replays the live preview as the phone schedules it: views arrive at a fixed interval while
/// each window takes a fixed time, on a simulated clock. Inference and fusion run for real, so
/// the preview shows which views the phone would have mapped by the time the user stops.
struct RealtimePreview {
    /// How the next live window is chosen.
    enum Policy: String {
        /// `FrameWindows` as the scanner app uses it.
        case current
        /// The scheduling before 2026-12-02: the newest complete window first, older ones left waiting.
        case newestFirst = "newest-first"
    }

    var policy = Policy.current
    /// Seconds between accepted views. `ScanSession.Limits.viewInterval` is the fastest the app accepts.
    var viewInterval = 0.33
    /// Seconds per window: prediction plus fusion and live mesh on an iPhone 16 Pro.
    var windowTime = 1.03
    /// Seconds for the first window, which also waits for the models to load. Defaults to `windowTime`.
    var firstWindowTime: Double?
    var maximumGap = FrameWindows.defaultMaximumLiveGap
    /// Adds every captured view to fusion as a triangulation partner, as the scanner app does.
    var sharesImages = true

    struct Result {
        var windows: [[Int]] = []
        var deferredWindows = 0
        var diagnostics: FusionDiagnostics?
        var mappedViews = 0
        var mesh = Mesh()
        var meshTimes: [Duration] = []
        /// Seconds from a view's capture until the preview first shows it, for every mapped view.
        var delays: [Double] = []
    }

    func run(_ views: [ScanFrame], depth: @MainActor ([ScanFrame]) async throws -> [DepthObservation]) async throws -> Result {
        let fusion = ScanFusion()
        var windows = FrameWindows(maximumLiveGap: maximumGap)
        var newestFirst = NewestFirstWindows()
        var result = Result()
        var shownAt: [Int: Double] = [:]
        var arrived = 0
        var clock = 0.0
        // The user stops right after the last view; a window still running then finishes.
        let stop = Double(views.count - 1) * viewInterval
        while clock <= stop {
            while arrived < views.count, Double(arrived) * viewInterval <= clock {
                let view = views[arrived]
                switch policy {
                case .current: windows.append(view)
                case .newestFirst: newestFirst.append(view)
                }
                if sharesImages { await fusion.addImage(view) }
                arrived += 1
            }
            let window = switch policy {
            case .current: windows.next(finishing: false)
            case .newestFirst: newestFirst.next()
            }
            guard let window else {
                guard arrived < views.count else { break }
                clock = Double(arrived) * viewInterval
                continue
            }
            result.windows.append(window.map(\.id))
            let observations = try await depth(window)
            clock += result.windows.count == 1 ? firstWindowTime ?? windowTime : windowTime
            do {
                _ = try await fusion.add(frames: window, depth: observations)
                let started = ContinuousClock.now
                result.mesh = try await fusion.liveMesh()
                result.meshTimes.append(started.duration(to: .now))
            } catch {}
            for id in await fusion.mappedFrameIDs where shownAt[id] == nil { shownAt[id] = clock }
        }
        result.diagnostics = await fusion.diagnostics()
        result.deferredWindows = result.diagnostics?.deferredWindows ?? 0
        result.mappedViews = shownAt.count
        result.delays = shownAt.map { id, time in time - Double(id) * viewInterval }.sorted()
        return result
    }
}

/// The live scheduling before 2026-12-02, kept to measure against: overlapping windows of
/// neighboring views, newest first, with older windows waiting until the scan finishes.
private struct NewestFirstWindows {
    private var pending: [[ScanFrame]] = []
    private var tail: [ScanFrame] = []

    mutating func append(_ frame: ScanFrame) {
        tail.append(frame)
        if tail.count == ModelInput.framesPerWindow {
            pending.append(tail)
            tail = [frame]
        }
    }

    mutating func next() -> [ScanFrame]? { pending.popLast() }
}

/// The share of reference points with a point of `points` within each distance.
func coverage(of reference: [SIMD3<Float>], by points: [SIMD3<Float>], within distances: [Float]) -> [Float] {
    guard let reach = distances.max(), reach > 0, !reference.isEmpty else { return distances.map { _ in 0 } }
    func cell(_ point: SIMD3<Float>) -> SIMD3<Int32> {
        SIMD3(Int32((point.x / reach).rounded(.down)), Int32((point.y / reach).rounded(.down)), Int32((point.z / reach).rounded(.down)))
    }
    var grid: [SIMD3<Int32>: [SIMD3<Float>]] = [:]
    for point in points { grid[cell(point), default: []].append(point) }
    var counts = [Int](repeating: 0, count: distances.count)
    for point in reference {
        let center = cell(point)
        var nearest = Float.infinity
        for x in Int32(-1)...1 {
            for y in Int32(-1)...1 {
                for z in Int32(-1)...1 {
                    for other in grid[center &+ SIMD3(x, y, z)] ?? [] { nearest = min(nearest, simd_distance(point, other)) }
                }
            }
        }
        for (index, distance) in distances.enumerated() where nearest <= distance { counts[index] += 1 }
    }
    return counts.map { Float($0) / Float(reference.count) }
}
