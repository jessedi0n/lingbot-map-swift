import Foundation
import LingBotMapCore
import simd

/// Metric depth for each recorded view, written by scripts/arkitscenes_to_lingbotscan.py.
struct GroundTruth {
    let side: Int
    let depths: [[Float]]

    init(url: URL) throws {
        let data = try Data(contentsOf: url)
        do {
            let decoded = try GroundTruthDepth(data: data)
            side = decoded.side
            depths = decoded.depths
        } catch {
            throw ValidationError("\(url.lastPathComponent) is not a valid depth file")
        }
    }

    /// LiDAR points of every view in world coordinates.
    func points(views: [ScanFrame], stride step: Int = 2) -> [SIMD3<Float>] {
        var points: [SIMD3<Float>] = []
        for (view, depth) in zip(views, depths) {
            let scale = Float(side) / Float(view.side)
            for row in stride(from: 0, to: side, by: step) {
                for column in stride(from: 0, to: side, by: step) {
                    let z = depth[row * side + column]
                    guard z > 0.1, z < 8 else { continue }
                    let x = (Float(column) / scale - view.intrinsics.z) / view.intrinsics.x * z
                    let y = (Float(row) / scale - view.intrinsics.w) / view.intrinsics.y * z
                    let world = view.transform * SIMD4(x, y, z, 1)
                    points.append(SIMD3(world.x, world.y, world.z))
                }
            }
        }
        return points
    }
}

/// Distances between two point sets, looked up in a uniform grid.
struct SurfaceComparison {
    /// Distance from each reconstructed point to the nearest ground-truth point, capped at `reach`.
    let accuracy: [Float]
    /// Distance from each ground-truth point to the nearest reconstructed point, capped at `reach`.
    let completeness: [Float]
    let reach: Float = 0.1

    init(reconstruction: [SIMD3<Float>], truth: [SIMD3<Float>]) {
        accuracy = Self.distances(from: reconstruction, to: Grid(truth, cell: 0.1), reach: 0.1)
        completeness = Self.distances(from: truth, to: Grid(reconstruction, cell: 0.1), reach: 0.1)
    }

    var summary: String {
        func share(_ values: [Float], within limit: Float) -> String {
            String(format: "%.0f%%", 100 * Float(values.count { $0 <= limit }) / Float(max(values.count, 1)))
        }
        let median = accuracy.isEmpty ? 0 : accuracy.sorted()[accuracy.count / 2]
        return String(format: "accuracy: median %.1f cm, ", median * 100)
            + "\(share(accuracy, within: 0.02)) within 2 cm, \(share(accuracy, within: 0.05)) within 5 cm; "
            + "completeness: \(share(completeness, within: 0.05)) of LiDAR points within 5 cm"
    }

    private struct Grid {
        let cell: Float
        var cells: [SIMD3<Int32>: [SIMD3<Float>]] = [:]

        init(_ points: [SIMD3<Float>], cell: Float) {
            self.cell = cell
            for point in points { cells[key(point), default: []].append(point) }
        }

        func key(_ point: SIMD3<Float>) -> SIMD3<Int32> {
            SIMD3(Int32(floor(point.x / cell)), Int32(floor(point.y / cell)), Int32(floor(point.z / cell)))
        }
    }

    private static func distances(from points: [SIMD3<Float>], to grid: Grid, reach: Float) -> [Float] {
        points.map { point in
            let center = grid.key(point)
            var best = reach
            for x in -1...1 {
                for y in -1...1 {
                    for z in -1...1 {
                        for other in grid.cells[center &+ SIMD3(Int32(x), Int32(y), Int32(z))] ?? [] {
                            best = min(best, simd_distance(point, other))
                        }
                    }
                }
            }
            return best
        }
    }
}

/// Separates registration error from the network's own depth error, per estimate.
struct DepthComparison {
    /// Median relative error of the depth as fusion corrected it.
    var registered: [Float] = []
    /// Median relative error after the best scale and shift fitted to the ground truth itself.
    var oracle: [Float] = []
    /// Median of corrected / true depth per estimate: above 1 is too far away.
    var bias: [Float] = []
    /// Triangulated anchor depth / true depth, over all anchors.
    var anchorRatios: [Float] = []
    /// Error with only a scale: the median ratio of the anchors, and the ideal one.
    var anchorScale: [Float] = []
    var oracleScale: [Float] = []

    init(_ diagnostics: FusionDiagnostics, truth: GroundTruth, side: Int) {
        let scale = Float(truth.side) / Float(side)
        func truthIndex(_ value: Int) -> Int { min(truth.side - 1, Int((Float(value) + 0.5) * scale)) }
        for estimate in diagnostics.estimates {
            guard let predicted = estimate.predictedDepth, let corrected = estimate.correctedDepth,
                  estimate.frameID < truth.depths.count else { continue }
            let target = truth.depths[estimate.frameID]
            var pairs: [(predicted: Float, corrected: Float, truth: Float)] = []
            for row in Swift.stride(from: 0, to: side, by: 2) {
                for column in Swift.stride(from: 0, to: side, by: 2) {
                    let value = target[truthIndex(row) * truth.side + truthIndex(column)]
                    let pixel = row * side + column
                    guard value > 0.1, value < 8, corrected[pixel] > 0 else { continue }
                    pairs.append((predicted[pixel], corrected[pixel], value))
                }
            }
            for anchor in estimate.anchors ?? [] {
                let value = target[truthIndex(anchor.pixel / side) * truth.side + truthIndex(anchor.pixel % side)]
                if value > 0.1, value < 8 { anchorRatios.append(anchor.metric / value) }
            }
            guard pairs.count > 200 else { continue }
            let truthScale = median(pairs.map { $0.truth / $0.predicted })
            oracleScale.append(median(pairs.map { abs(truthScale * $0.predicted / $0.truth - 1) }))
            if let anchors = estimate.anchors, anchors.count >= 10 {
                let scale = median(anchors.map { $0.metric / predicted[$0.pixel] })
                anchorScale.append(median(pairs.map { abs(scale * $0.predicted / $0.truth - 1) }))
            }
            registered.append(median(pairs.map { abs($0.corrected / $0.truth - 1) }))
            bias.append(median(pairs.map { $0.corrected / $0.truth }))
            // Least squares fit of truth ≈ a · predicted + b.
            let n = Float(pairs.count)
            let sx = pairs.reduce(0) { $0 + $1.predicted }, sy = pairs.reduce(0) { $0 + $1.truth }
            let sxx = pairs.reduce(0) { $0 + $1.predicted * $1.predicted }, sxy = pairs.reduce(0) { $0 + $1.predicted * $1.truth }
            let a = (n * sxy - sx * sy) / (n * sxx - sx * sx), b = (sy - a * sx) / n
            oracle.append(median(pairs.map { abs((a * $0.predicted + b) / $0.truth - 1) }))
        }
    }

    var summary: String {
        String(format: "per-view depth error: %.1f%% as registered, %.1f%% with an ideal scale and shift (network limit)",
               median(registered) * 100, median(oracle) * 100)
            + String(format: "\n  triangulated anchors: %d, depth / true depth median %.3f, middle half %.3f–%.3f",
                     anchorRatios.count, median(anchorRatios), quantile(anchorRatios, 0.25), quantile(anchorRatios, 0.75))
            + String(format: "\n  scale only: %.1f%% from the anchors' median ratio (%d estimates), %.1f%% ideal",
                     median(anchorScale) * 100, anchorScale.count, median(oracleScale) * 100).replacingOccurrences(of: "nan", with: "–")
            + "\n  scale bias per estimate: " + bias.map { String(format: "%+.0f", ($0 - 1) * 100) }.joined(separator: " ")
    }

    private func quantile(_ values: [Float], _ q: Float) -> Float {
        values.isEmpty ? .nan : values.sorted()[Int(Float(values.count - 1) * q)]
    }

    private func median(_ values: [Float]) -> Float {
        values.isEmpty ? .nan : values.sorted()[values.count / 2]
    }
}
