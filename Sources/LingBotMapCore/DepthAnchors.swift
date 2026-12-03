import Foundation
import simd

/// A frame prepared for matching against other frames.
struct MatchImage: Sendable {
    let frame: ScanFrame
    let worldToCamera: simd_float4x4
    let gray: [Float]

    init(_ frame: ScanFrame) {
        self.frame = frame
        worldToCamera = frame.transform.inverse
        let count = frame.rgb.count / 4
        gray = frame.rgb.withUnsafeBufferPointer { rgb in
            [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
                for index in 0..<count {
                    let base = index * 4
                    buffer[index] = 0.299 * Float(rgb[base]) + 0.587 * Float(rgb[base + 1]) + 0.114 * Float(rgb[base + 2])
                }
                initialized = count
            }
        }
    }

    private init(frame: ScanFrame, gray: [Float]) {
        self.frame = frame
        self.gray = gray
        worldToCamera = frame.transform.inverse
    }

    func replacingTransform(_ transform: simd_float4x4) -> Self {
        Self(frame: ScanFrame(id: frame.id, rgb: frame.rgb, size: frame.size,
                              transform: transform, intrinsics: frame.intrinsics), gray: gray)
    }
}

/// Triangulates sparse metric depths from image detail and ARKit poses. The
/// network’s camera translations are too unreliable to set metric scale.
enum DepthAnchors {
    private static let radius = 3
    private static let patch = 49

    static func find(in image: MatchImage, others: [MatchImage], depth: [Float]) -> [DepthCorrection.Sample] {
        let size = image.frame.size
        let width = size.width
        let cellWidth = width / 40, cellHeight = size.height / 40
        guard cellWidth > 0, cellHeight > 0, depth.count == size.pixelCount else { return [] }
        // Keep the same depth search step in pixels at every input size.
        let candidates = max(5, 96 * size.shortEdge / ModelInput.previewSide)
        // Prefer enough parallax, then similar viewpoints.
        let views = others.filter { other in
            let baseline = simd_distance(other.frame.position, image.frame.position)
            let facing = simd_dot(other.frame.transform.columns.2, image.frame.transform.columns.2)
            return (0.04...0.6).contains(baseline) && facing > 0.8
        }.sorted { score($0, image) < score($1, image) }.prefix(3)
        guard !views.isEmpty else { return [] }

        let intrinsics = image.frame.intrinsics
        let nearest: Float = 1 / 0.3, farthest: Float = 1 / 10
        let step = (nearest - farthest) / Float(candidates - 1)
        let distances = (0..<candidates).map { 1 / (nearest - Float($0) * step) }
        let relative = views.map { $0.worldToCamera * image.frame.transform }
        var samples: [DepthCorrection.Sample] = []
        var scores = [Float](repeating: 0, count: candidates)
        var used = [Int](repeating: 0, count: candidates)
        var reference = [Float](repeating: 0, count: patch)

        image.gray.withUnsafeBufferPointer { gray in
            for cellY in 1..<39 {
                for cellX in 1..<39 {
                    guard let pixel = detail(in: gray, x: cellX * cellWidth, y: cellY * cellHeight,
                                             cellWidth: cellWidth, cellHeight: cellHeight, size: size) else { continue }
                    let x = pixel % width, y = pixel / width
                    let predicted = depth[pixel]
                    guard predicted.isFinite, predicted > 0,
                          let referenceSum = normalize(gray, x: x, y: y, width: width, into: &reference) else { continue }
                    let slope = SIMD2(
                        min(max((depth[pixel + 2] - depth[pixel - 2]) / (4 * predicted), -0.05), 0.05),
                        min(max((depth[pixel + 2 * width] - depth[pixel - 2 * width]) / (4 * predicted), -0.05), 0.05)
                    )
                    let ray = SIMD4((Float(x) - intrinsics.z) / intrinsics.x, (Float(y) - intrinsics.w) / intrinsics.y, 1, 0)
                    let rayX = SIMD4((ray.x + 1 / intrinsics.x) * (1 + slope.x), ray.y * (1 + slope.x), 1 + slope.x, 0)
                    let rayY = SIMD4(ray.x * (1 + slope.y), (ray.y + 1 / intrinsics.y) * (1 + slope.y), 1 + slope.y, 0)
                    for index in 0..<candidates {
                        scores[index] = 0
                        used[index] = 0
                    }
                    reference.withUnsafeBufferPointer { ref in
                        for (view, transform) in zip(views, relative) {
                            let ray = transform * ray, rayX = transform * rayX, rayY = transform * rayY
                            let target = view.frame.intrinsics
                            view.gray.withUnsafeBufferPointer { other in
                                for index in 0..<candidates {
                                    let distance = distances[index]
                                    guard let center = project(ray, distance, transform, target),
                                          let right = project(rayX, distance, transform, target),
                                          let below = project(rayY, distance, transform, target) else { continue }
                                    let across = right - center, down = below - center
                                    // Strongly stretched patches can match anything.
                                    let area = across.x * down.y - across.y * down.x
                                    guard (0.4...2.5).contains(area),
                                          let value = correlate(ref, referenceSum: referenceSum, with: other, at: center, across, down, size: view.frame.size) else { continue }
                                    scores[index] += value
                                    used[index] += 1
                                }
                            }
                        }
                    }
                    if let found = peak(scores, used, views: views.count, candidates: candidates) {
                        let metric = 1 / (nearest - found * step)
                        samples.append(.init(pixel: pixel, predicted: predicted, metric: metric))
                    }
                }
            }
        }
        return samples
    }

    private static func score(_ other: MatchImage, _ image: MatchImage) -> Float {
        let baseline = simd_distance(other.frame.position, image.frame.position)
        let facing = simd_dot(other.frame.transform.columns.2, image.frame.transform.columns.2)
        return abs(baseline - 0.3) + 2 * (1 - facing)
    }

    private static func peak(_ scores: [Float], _ used: [Int], views: Int, candidates: Int) -> Float? {
        let required = min(2, views)
        func score(_ index: Int) -> Float { used[index] >= required ? scores[index] / Float(used[index]) : -1 }
        var best = 1
        for index in 1..<(candidates - 1) where score(index) > score(best) { best = index }
        let value = score(best)
        // The far end cannot separate distant points from missing parallax.
        guard value > 0.82, best < candidates - 3, score(best - 1) > -1, score(best + 1) > -1 else { return nil }
        var runnerUp: Float = -1
        for index in 0..<candidates where abs(index - best) > 3 {
            runnerUp = max(runnerUp, score(index))
        }
        let curvature = score(best - 1) - 2 * value + score(best + 1)
        guard value - runnerUp > 0.08, curvature < -0.004 else { return nil }
        return Float(best) + 0.5 * (score(best - 1) - score(best + 1)) / curvature
    }

    private static func detail(in gray: UnsafeBufferPointer<Float>, x: Int, y: Int, cellWidth: Int, cellHeight: Int, size: FrameSize) -> Int? {
        var strongest: Float = 10
        var pixel: Int?
        let top = max(y, radius), bottom = min(y + cellHeight, size.height - radius)
        let left = max(x, radius), right = min(x + cellWidth, size.width - radius)
        guard top < bottom, left < right else { return nil }
        for row in top..<bottom {
            for column in left..<right {
                let index = row * size.width + column
                let gradient = abs(gray[index + 1] - gray[index - 1]) + abs(gray[index + size.width] - gray[index - size.width])
                if gradient > strongest { (strongest, pixel) = (gradient, index) }
            }
        }
        return pixel
    }

    private static func project(
        _ ray: SIMD4<Float>, _ distance: Float, _ transform: simd_float4x4, _ intrinsics: SIMD4<Float>
    ) -> SIMD2<Float>? {
        let point = ray * distance + transform.columns.3
        guard point.z > 0.1 else { return nil }
        return SIMD2(point.x / point.z * intrinsics.x + intrinsics.z, point.y / point.z * intrinsics.y + intrinsics.w)
    }

    private static func normalize(_ gray: UnsafeBufferPointer<Float>, x: Int, y: Int, width: Int, into values: inout [Float]) -> Double? {
        var index = 0
        for row in (y - radius)...(y + radius) {
            let rowBase = row * width
            for column in (x - radius)...(x + radius) {
                values[index] = gray[rowBase + column]
                index += 1
            }
        }
        guard standardize(&values) else { return nil }
        var sum = 0.0
        for value in values { sum += Double(value) }
        return sum
    }

    private static func standardize(_ values: inout [Float]) -> Bool {
        var mean: Float = 0
        for value in values { mean += value }
        mean /= Float(patch)
        var energy: Float = 0
        for index in 0..<patch {
            values[index] -= mean
            energy += values[index] * values[index]
        }
        // Below this, sensor noise dominates the patch.
        guard energy > 9 * Float(patch) else { return false }
        let inverse = 1 / energy.squareRoot()
        for index in 0..<patch { values[index] *= inverse }
        return true
    }

    private static func correlate(
        _ reference: UnsafeBufferPointer<Float>, referenceSum: Double, with gray: UnsafeBufferPointer<Float>,
        at center: SIMD2<Float>, _ across: SIMD2<Float>, _ down: SIMD2<Float>, size: FrameSize
    ) -> Float? {
        let reach = Float(radius) * (abs(across) + abs(down))
        let maxX = size.width - 2, maxY = size.height - 2
        guard center.x - reach.x >= 0, center.y - reach.y >= 0,
              center.x + reach.x < Float(maxX), center.y + reach.y < Float(maxY) else { return nil }
        var sumW = 0.0
        var sumW2 = 0.0
        var dotRW = 0.0
        var index = 0
        let rowOffset = Float(radius) * across
        for row in -radius...radius {
            var point = center + Float(row) * down - rowOffset
            for _ in -radius...radius {
                let x = min(max(Int(point.x), 0), maxX)
                let y = min(max(Int(point.y), 0), maxY)
                let u = point.x - Float(x), v = point.y - Float(y)
                let base = y * size.width + x
                let top = gray[base] * (1 - u) + gray[base + 1] * u
                let bottom = gray[base + size.width] * (1 - u) + gray[base + size.width + 1] * u
                let value = Double(top * (1 - v) + bottom * v)
                sumW += value
                sumW2 += value * value
                dotRW += Double(reference[index]) * value
                index += 1
                point += across
            }
        }
        let mean = sumW / Double(patch)
        let energy = sumW2 - sumW * mean
        guard energy > Double(9 * patch) else { return -0.2 }
        return Float((dotRW - mean * referenceSum) / energy.squareRoot())
    }
}
