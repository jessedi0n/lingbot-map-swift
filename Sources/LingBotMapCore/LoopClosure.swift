import Foundation
import simd

/// Thresholds for the opt-in loop closure pass over registered views.
public struct LoopClosureConfig: Sendable {
    public let minFrameSeparation: Int
    public let maxDistance: Float
    public let minViewingDirectionCosine: Float
    public let minVisualSimilarity: Float
    public let minInliers: Int
    public let maxMedianError: Float
    public let maxTranslationCorrection: Float
    public let maxRotationCorrectionDegrees: Float
    /// Largest relative depth-scale difference between the two views (as a fraction) that
    /// verification will factor out of the rigid correction. Monocular depth maps of the same
    /// surface can disagree in scale; larger differences mean the depth itself is unreliable.
    public let maxDepthScaleDifference: Float
    /// A verified loop moves cameras only when a nearby pair whose depth comes from a different
    /// network window measures the same correction, within this distance at the revisiting camera
    /// and `maxConfirmationRotationDegrees`. Each window's depth carries its own tilt and shape
    /// error, which alignment would otherwise read as drift. On the iPhone LiDAR test rooms, pairs
    /// aligned on LiDAR depth agreed within 2.5° in 10 of 11 comparisons, while pairs from
    /// different network windows disagreed by 3.2–6.8°.
    public let maxConfirmationDistance: Float
    public let maxConfirmationRotationDegrees: Float

    public init(
        minFrameSeparation: Int = 10, maxDistance: Float = 0.75, minViewingDirectionCosine: Float = 0.92,
        minVisualSimilarity: Float = 0.70, minInliers: Int = 120, maxMedianError: Float = 0.02,
        maxTranslationCorrection: Float = 0.25, maxRotationCorrectionDegrees: Float = 10,
        maxDepthScaleDifference: Float = 0.25, maxConfirmationDistance: Float = 0.15,
        maxConfirmationRotationDegrees: Float = 2.5
    ) {
        self.minFrameSeparation = max(2, minFrameSeparation)
        self.maxDistance = maxDistance
        self.minViewingDirectionCosine = minViewingDirectionCosine
        self.minVisualSimilarity = minVisualSimilarity
        self.minInliers = max(6, minInliers)
        self.maxMedianError = maxMedianError
        self.maxTranslationCorrection = maxTranslationCorrection
        self.maxRotationCorrectionDegrees = maxRotationCorrectionDegrees
        self.maxDepthScaleDifference = max(0, maxDepthScaleDifference)
        self.maxConfirmationDistance = maxConfirmationDistance
        self.maxConfirmationRotationDegrees = maxConfirmationRotationDegrees
    }
}

public struct LoopClosureConstraint: Sendable {
    /// Indices into the trajectory of unique registered frames, sorted by frame ID.
    public let fromIndex: Int
    public let toIndex: Int
    /// Maps points in camera `toIndex` into camera `fromIndex`. Rigid: the depth-scale
    /// difference between the two views is factored out into `depthScale`.
    public let relativeTransform: simd_float4x4
    /// Factor that brings view `toIndex`'s depth to view `fromIndex`'s depth scale:
    /// `relativeTransform * (depthScale * point)` lands on view `fromIndex`'s surface.
    /// Monocular depth error, not camera drift, so it never moves a camera.
    public let depthScale: Float
    /// Smaller of the two directional inlier counts.
    public let inlierCount: Int
    /// Larger of the two directional median point-to-plane errors, in meters.
    public let medianError: Float
    public let visualSimilarity: Float
}

public struct LoopClosureReport: Sendable {
    /// Number of candidate pairs sent to geometric verification.
    public let candidatesChecked: Int
    /// Verified loops that an independent depth window confirmed. Only these correct the poses.
    public let acceptedLoops: [LoopClosureConstraint]
    /// Verified loops that no other depth window confirmed. They leave the poses unchanged.
    public let unconfirmedLoops: [LoopClosureConstraint]
    /// The optimization applied to the scan, when a verified loop improved the graph.
    public let poseGraph: PoseGraphResult?
}

enum LoopClosureDetector {
    private struct Candidate {
        let from: Int
        let to: Int
        let similarity: Float
        let distance: Float
    }

    private struct Descriptor {
        static let grid = 8
        let luma: [Float]
        let gradients: [Float]
    }

    /// The input contains one registered depth estimate per frame, in chronological order.
    static func detect(
        in views: [DepthEstimate], config: LoopClosureConfig
    ) -> (checked: Int, loops: [LoopClosureConstraint]) {
        guard views.count > config.minFrameSeparation, !Task.isCancelled else { return (0, []) }
        let descriptors = views.map { $0.isAnchored ? descriptor($0.image) : nil }
        var candidates: [Candidate] = []
        for to in config.minFrameSeparation..<views.count {
            guard let target = descriptors[to] else { continue }
            let second = views[to].frame
            for from in 0...(to - config.minFrameSeparation) {
                guard let source = descriptors[from] else { continue }
                let first = views[from].frame
                let distance = simd_distance(first.position, second.position)
                let facing = simd_dot(first.transform.columns.2, second.transform.columns.2)
                guard distance <= config.maxDistance, facing >= config.minViewingDirectionCosine else { continue }
                let similarity = min(1, Self.similarity(source, target))
                guard similarity >= config.minVisualSimilarity else { continue }
                candidates.append(Candidate(from: from, to: to, similarity: similarity, distance: distance))
            }
        }
        candidates.sort {
            $0.similarity == $1.similarity ? $0.distance < $1.distance : $0.similarity > $1.similarity
        }

        var checked = 0
        var loops: [LoopClosureConstraint] = []
        for candidate in candidates {
            guard checked < 24, loops.count < 6, !Task.isCancelled else { break }
            // Nearby pairs usually see the same surface. Give each revisit one vote.
            guard !loops.contains(where: {
                abs($0.fromIndex - candidate.from) <= 3 && abs($0.toIndex - candidate.to) <= 3
            }) else { continue }
            checked += 1
            if let loop = verify(candidate.from, candidate.to, views: views, similarity: candidate.similarity, config: config) {
                loops.append(loop)
            }
        }
        return (checked, loops)
    }

    private static func descriptor(_ image: MatchImage) -> Descriptor? {
        let size = image.frame.size
        let width = size.width, height = size.height
        let grid = Descriptor.grid
        guard size.shortEdge >= 2 * grid, image.gray.count == size.pixelCount else { return nil }
        var luma: [Float] = []
        var gradients: [Float] = []
        luma.reserveCapacity(grid * grid)
        gradients.reserveCapacity(grid * grid)
        for row in 0..<grid {
            for column in 0..<grid {
                var total: Float = 0, gradient: Float = 0, count: Float = 0
                let rows = max(1, row * height / grid)..<min(height - 1, (row + 1) * height / grid)
                let columns = max(1, column * width / grid)..<min(width - 1, (column + 1) * width / grid)
                for y in stride(from: rows.lowerBound, to: rows.upperBound, by: 2) {
                    for x in stride(from: columns.lowerBound, to: columns.upperBound, by: 2) {
                        let index = y * width + x
                        total += image.gray[index]
                        gradient += abs(image.gray[index + 1] - image.gray[index - 1])
                        gradient += abs(image.gray[index + width] - image.gray[index - width])
                        count += 1
                    }
                }
                luma.append(total / count)
                gradients.append(gradient / count)
            }
        }
        func hasContrast(_ values: [Float], minimum: Float) -> Bool {
            let count = Float(values.count)
            let mean = values.reduce(0, +) / count
            let energy = values.reduce(Float.zero) { $0 + ($1 - mean) * ($1 - mean) }
            return energy >= minimum * minimum * count
        }
        guard hasContrast(luma, minimum: 4) || hasContrast(gradients, minimum: 2) else { return nil }
        return Descriptor(luma: luma, gradients: gradients)
    }

    /// Shift-tolerant (±1 cell) cosine similarity across the 8×8 grid so a small yaw/pitch offset
    /// on revisit (within `minViewingDirectionCosine`) doesn't hide genuine loop closures from ICP.
    private static func similarity(_ a: Descriptor, _ b: Descriptor) -> Float {
        let grid = Descriptor.grid
        func cosine(_ u: [Float], _ v: [Float], dx: Int, dy: Int, minimumContrast: Float) -> Float? {
            let r0a = max(0, dy), r1a = min(grid, grid + dy)
            let c0a = max(0, dx), c1a = min(grid, grid + dx)
            let count = Float((r1a - r0a) * (c1a - c0a))
            var meanU: Float = 0, meanV: Float = 0
            for r in r0a..<r1a {
                let rowA = r * grid, rowB = (r - dy) * grid
                for c in c0a..<c1a {
                    meanU += u[rowA + c]
                    meanV += v[rowB + c - dx]
                }
            }
            meanU /= count; meanV /= count
            var dot: Float = 0, normU: Float = 0, normV: Float = 0
            for r in r0a..<r1a {
                let rowA = r * grid, rowB = (r - dy) * grid
                for c in c0a..<c1a {
                    let du = u[rowA + c] - meanU
                    let dv = v[rowB + c - dx] - meanV
                    dot += du * dv
                    normU += du * du
                    normV += dv * dv
                }
            }
            let floor = minimumContrast * minimumContrast * count
            guard normU >= floor, normV >= floor else { return nil }
            return dot / (normU * normV).squareRoot()
        }

        var best: Float = -1
        for dy in -1...1 {
            for dx in -1...1 {
                let appearance = cosine(a.luma, b.luma, dx: dx, dy: dy, minimumContrast: 4)
                let texture = cosine(a.gradients, b.gradients, dx: dx, dy: dy, minimumContrast: 2)
                let score: Float
                switch (appearance, texture) {
                case let (a?, t?): score = 0.75 * a + 0.25 * t
                case let (a?, nil): score = a
                case let (nil, t?): score = t
                case (nil, nil): continue
                }
                if score > best { best = score }
            }
        }
        return best
    }

    /// Checks a verified loop against pairs within three views of it whose depth comes from another
    /// network window on at least one side. Each window's depth carries its own scale, tilt, and
    /// shape error, so a correction that only one window measures is more likely depth error than
    /// camera drift. Requires at least one agreeing pair and no more disagreeing than agreeing ones.
    static func isConfirmed(_ loop: LoopClosureConstraint, in views: [DepthEstimate], config: LoopClosureConfig) -> Bool {
        let reach = 3
        var pairs: [(from: Int, to: Int)] = []
        for from in max(0, loop.fromIndex - reach)...min(views.count - 1, loop.fromIndex + reach) {
            for to in max(0, loop.toIndex - reach)...min(views.count - 1, loop.toIndex + reach) {
                guard to - from >= config.minFrameSeparation, views[from].isAnchored, views[to].isAnchored,
                      views[from].window != views[loop.fromIndex].window || views[to].window != views[loop.toIndex].window
                else { continue }
                pairs.append((from, to))
            }
        }
        pairs.sort {
            abs($0.from - loop.fromIndex) + abs($0.to - loop.toIndex) < abs($1.from - loop.fromIndex) + abs($1.to - loop.toIndex)
        }

        let reference = worldCorrection(loop, in: views)
        let camera = SIMD3<Double>(views[loop.toIndex].frame.position)
        var agreeing = 0, disagreeing = 0
        for pair in pairs.prefix(8) {
            guard !Task.isCancelled else { return false }
            guard let other = verify(pair.from, pair.to, views: views, similarity: loop.visualSimilarity, config: config)
            else { continue }
            let correction = worldCorrection(other, in: views)
            let distance = simd_distance(reference.act(camera), correction.act(camera))
            let degrees = simd_length((reference.inverse * correction).rotationLog) * 180 / .pi
            if distance <= Double(config.maxConfirmationDistance), degrees <= Double(config.maxConfirmationRotationDegrees) {
                agreeing += 1
            } else {
                disagreeing += 1
            }
        }
        return agreeing > 0 && agreeing >= disagreeing
    }

    /// The world-space motion that moves camera `toIndex` to where the loop says it is,
    /// relative to camera `fromIndex`. Pairs that measure the same drift agree on it.
    private static func worldCorrection(_ loop: LoopClosureConstraint, in views: [DepthEstimate]) -> RigidPose {
        RigidPose(views[loop.fromIndex].frame.transform) * RigidPose(loop.relativeTransform)
            * RigidPose(views[loop.toIndex].frame.transform).inverse
    }

    private struct Sample {
        let point: SIMD3<Float>
        let luma: Float
        let tile: Int
    }

    private struct Match {
        let point: SIMD3<Float>
        let normal: SIMD3<Float>
        let error: Float
        let sourceLuma: Float
        let targetLuma: Float
        let tile: Int
        /// From the source camera center to `point`, in the target camera: the direction a
        /// source depth-scale change moves the point.
        let ray: SIMD3<Float>
    }

    private static func samples(in view: DepthEstimate) -> [Sample] {
        let width = view.size.width, height = view.size.height
        let stepX = max(1, width / 28), stepY = max(1, height / 28)
        var samples: [Sample] = []
        for row in stride(from: 1 + stepY / 2, to: height - 1, by: stepY) {
            for column in stride(from: 1 + stepX / 2, to: width - 1, by: stepX) {
                let pixel = row * view.size.width + column
                guard let depth = view.metricDepth(at: pixel, minimumConfidence: 2), !view.isOnEdge(pixel) else { continue }
                let intrinsics = view.frame.intrinsics
                let point = ray(x: Float(column), y: Float(row), intrinsics) * depth
                let tile = (row * 4 / height) * 4 + column * 4 / width
                samples.append(Sample(point: point, luma: view.image.gray[pixel], tile: tile))
            }
        }
        return samples
    }

    private static func ray(x: Float, y: Float, _ intrinsics: SIMD4<Float>) -> SIMD3<Float> {
        SIMD3((x - intrinsics.z) / intrinsics.x, (y - intrinsics.w) / intrinsics.y, 1)
    }

    /// Projective ICP pairs a transformed point with a subpixel surface sample
    /// in the target depth map. Skip cells that straddle depth discontinuities.
    /// `scale` multiplies sample depths before `transform` and `targetScale` after it, so a
    /// depth-scale difference between the views moves points along their camera rays.
    private static func matches(
        _ samples: [Sample], in view: DepthEstimate, transform: RigidPose,
        scale: Float = 1, targetScale: Float = 1, maxDistance: Float
    ) -> [Match] {
        let intrinsics = view.frame.intrinsics
        let matrix = transform.matrix
        return samples.compactMap { sample in
            let transformed = targetScale * (matrix * SIMD4(scale * sample.point, 1))
            guard transformed.z > 0.15 else { return nil }
            let x = transformed.x / transformed.z * intrinsics.x + intrinsics.z
            let y = transformed.y / transformed.z * intrinsics.y + intrinsics.w
            guard x >= 1, y >= 1, x < Float(view.size.width - 2), y < Float(view.size.height - 2) else { return nil }
            let column = Int(x), row = Int(y)
            let pixel = row * view.size.width + column, below = pixel + view.size.width
            guard let d00 = view.metricDepth(at: pixel, minimumConfidence: 2),
                  let d10 = view.metricDepth(at: pixel + 1, minimumConfidence: 2),
                  let d01 = view.metricDepth(at: below, minimumConfidence: 2),
                  let d11 = view.metricDepth(at: below + 1, minimumConfidence: 2) else { return nil }
            let nearest = min(d00, d10, d01, d11), farthest = max(d00, d10, d01, d11)
            guard farthest - nearest <= max(0.04, nearest * 0.04) else { return nil }

            let u = x - Float(column), v = y - Float(row)
            // Inverse depth is affine across an image of a plane.
            let depth = 1 / interpolate(1 / d00, 1 / d10, 1 / d01, 1 / d11, u: u, v: v)
            let target = ray(x: x, y: y, intrinsics) * depth
            let point = SIMD3(transformed.x, transformed.y, transformed.z)
            let delta = point - target
            guard simd_length_squared(delta) <= maxDistance * maxDistance else { return nil }

            let origin = ray(x: Float(column), y: Float(row), intrinsics) * d00
            let across = ray(x: Float(column + 1), y: Float(row), intrinsics) * d10 - origin
            let down = ray(x: Float(column), y: Float(row + 1), intrinsics) * d01 - origin
            let normal = simd_normalize(simd_cross(across, down))
            let error = simd_dot(delta, normal)
            guard error.isFinite else { return nil }
            let gray = view.image.gray
            let luma = interpolate(gray[pixel], gray[pixel + 1], gray[below], gray[below + 1], u: u, v: v)
            return Match(point: point, normal: normal, error: error, sourceLuma: sample.luma, targetLuma: luma,
                         tile: sample.tile, ray: point - targetScale * SIMD3(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z))
        }
    }

    private static func interpolate(_ a: Float, _ b: Float, _ c: Float, _ d: Float, u: Float, v: Float) -> Float {
        let top = a + u * (b - a), bottom = c + u * (d - c)
        return top + v * (bottom - top)
    }

    /// Aligns the two depth maps with a similarity: a rigid motion plus one relative depth scale.
    ///
    /// Each view's monocular depth carries its own residual scale error. Rigid ICP would explain a
    /// scale mismatch with a fake camera motion (an 8% mismatch 2.5 m from a wall reads as 20 cm of
    /// drift). Points scale along their camera rays while a camera motion moves every point alike,
    /// so with depth variation in view the two separate. Only the rigid part becomes the constraint.
    static func verify(
        _ fromIndex: Int, _ toIndex: Int, views: [DepthEstimate], similarity: Float, config: LoopClosureConfig
    ) -> LoopClosureConstraint? {
        let from = views[fromIndex], to = views[toIndex]
        let forward = samples(in: to), backward = samples(in: from)
        guard min(forward.count, backward.count) >= config.minInliers else { return nil }
        let initial = RigidPose(from.frame.transform).inverse * RigidPose(to.frame.transform)
        guard initial.isFinite else { return nil }
        var current = initial
        var logScale: Double = 0
        let maxLogScale = Double(log1p(config.maxDepthScaleDifference))
        for iteration in 0..<15 {
            guard !Task.isCancelled else { return nil }
            let pairs = matches(forward, in: from, transform: current, scale: Float(Foundation.exp(logScale)),
                                maxDistance: iteration < 3 ? 0.30 : 0.12)
                .sorted { abs($0.error) < abs($1.error) }
            guard pairs.count >= config.minInliers else { return nil }
            let trimmed = pairs.prefix(pairs.count * 4 / 5)
            // Trimming can remove a small, well-constrained surface at the edge of the overlap.
            guard let step = increment(trimmed) ?? increment(pairs[...]) else { return nil }
            let angle = simd_length(step.rotation), distance = simd_length(step.translation)
            let damping = min(1, 0.08 / max(angle, 1e-8), 0.10 / max(distance, 1e-8), 0.05 / max(abs(step.scale), 1e-8))
            current = RigidPose.exp(rotation: damping * step.rotation, translation: damping * step.translation) * current
            logScale += damping * step.scale
            let correction = initial.inverse * current
            guard abs(logScale) <= maxLogScale,
                  simd_length(correction.translation) <= Double(config.maxTranslationCorrection),
                  simd_length(correction.rotationLog) * 180 / .pi <= Double(config.maxRotationCorrectionDegrees) else { return nil }
            if angle < 1e-5, distance < 1e-5, abs(step.scale) < 1e-5 { break }
        }

        let scale = Float(Foundation.exp(logScale))
        guard let a = verifyOverlap(forward, in: from, transform: current, scale: scale, targetScale: 1, config: config),
              let b = verifyOverlap(backward, in: to, transform: current.inverse, scale: 1, targetScale: 1 / scale, config: config)
        else { return nil }
        return LoopClosureConstraint(fromIndex: fromIndex, toIndex: toIndex, relativeTransform: current.matrix,
                                     depthScale: scale, inlierCount: min(a.count, b.count), medianError: max(a.error, b.error),
                                     visualSimilarity: similarity)
    }

    private static func verifyOverlap(
        _ samples: [Sample], in view: DepthEstimate, transform: RigidPose, scale: Float, targetScale: Float,
        config: LoopClosureConfig
    ) -> (count: Int, error: Float)? {
        let pairs = matches(samples, in: view, transform: transform, scale: scale, targetScale: targetScale, maxDistance: 0.08)
        let inliers = pairs.filter { abs($0.error) <= 2 * config.maxMedianError }
        guard inliers.count >= config.minInliers, inliers.count * 5 >= samples.count * 2,
              inliers.count * 4 >= pairs.count * 3,
              let error = median(inliers.map { abs($0.error) }), error <= config.maxMedianError else { return nil }

        var tiles = [Int](repeating: 0, count: 16)
        var sums = SIMD8<Double>.zero
        for match in inliers {
            tiles[match.tile] += 1
            let a = Double(match.sourceLuma), b = Double(match.targetLuma)
            sums += SIMD8(a, b, a * a, b * b, a * b, 0, 0, 0)
        }
        let count = Double(inliers.count)
        let varianceA = sums[2] - sums[0] * sums[0] / count
        let varianceB = sums[3] - sums[1] * sums[1] / count
        let covariance = sums[4] - sums[0] * sums[1] / count
        // Textured samples should agree at their reprojected locations after alignment.
        guard tiles.count(where: { $0 >= 4 }) >= 6,
              min(varianceA, varianceB) >= 16 * count, covariance >= 0.65 * sqrt(varianceA * varianceB),
              increment(inliers[...], estimatesScale: false) != nil else { return nil }
        return (inliers.count, error)
    }

    /// One Gauss-Newton step of point-to-plane ICP over rotation, translation, and, when
    /// `estimatesScale`, the log of the source depth scale.
    private static func increment(
        _ inliers: ArraySlice<Match>, estimatesScale: Bool = true
    ) -> (rotation: SIMD3<Double>, translation: SIMD3<Double>, scale: Double)? {
        let size = estimatesScale ? 7 : 6
        var lower = [Double](repeating: 0, count: size * size)
        var rhs = SIMD8<Double>.zero
        for match in inliers {
            let moment = simd_cross(match.point, match.normal)
            let jacobian = SIMD8<Double>(Double(moment.x), Double(moment.y), Double(moment.z),
                                         Double(match.normal.x), Double(match.normal.y), Double(match.normal.z),
                                         Double(simd_dot(match.ray, match.normal)), 0)
            let error = Double(match.error)
            let weight = min(1, 0.02 / max(abs(error), 1e-8))
            rhs -= jacobian * (weight * error)
            for row in 0..<size {
                for column in 0...row {
                    lower[row * size + column] += weight * jacobian[row] * jacobian[column]
                }
            }
        }

        // Cholesky pivots reject poorly constrained geometry such as one wall or a straight
        // corridor, where the result could slide along the surface, and scenes without enough
        // depth variation to tell a depth-scale difference from motion along the view direction.
        for row in 0..<size {
            for column in 0...row {
                let index = row * size + column
                var value = lower[index]
                for k in 0..<column { value -= lower[row * size + k] * lower[column * size + k] }
                if row == column {
                    guard value > max(0.005 * lower[index], 0.001 * Double(inliers.count)) else { return nil }
                    lower[index] = value.squareRoot()
                } else {
                    lower[index] = value / lower[column * size + column]
                }
            }
            for k in 0..<row { rhs[row] -= lower[row * size + k] * rhs[k] }
            rhs[row] /= lower[row * size + row]
        }
        for row in (0..<size).reversed() {
            for k in (row + 1)..<size { rhs[row] -= lower[k * size + row] * rhs[k] }
            rhs[row] /= lower[row * size + row]
        }
        return (SIMD3(rhs[0], rhs[1], rhs[2]), SIMD3(rhs[3], rhs[4], rhs[5]), size == 7 ? rhs[6] : 0)
    }
}

/// Offline evaluation of loop constraints against metric ground-truth depth (for example the
/// Debug LiDAR recorder). Not used during reconstruction.
package enum LoopClosureGroundTruth {
    /// Verifies the pair with ground-truth depth and returns how far `constraint` is from that
    /// alignment, and how far the tracked (ARKit) relative pose is from it. Nil when the ground
    /// truth alone does not pass verification.
    package static func errors(
        of constraint: LoopClosureConstraint, from: ScanFrame, to: ScanFrame, truth: GroundTruthDepth,
        fromTruthIndex: Int, toTruthIndex: Int
    ) -> (constraint: (meters: Float, degrees: Float), tracked: (meters: Float, degrees: Float), depthScale: Float)? {
        func estimate(_ frame: ScanFrame, _ index: Int) -> DepthEstimate? {
            guard truth.depths.indices.contains(index) else { return nil }
            let size = frame.size
            var depth = [Float](repeating: 0, count: size.pixelCount)
            for pixel in depth.indices {
                let x = (pixel % size.width) * truth.size.width / size.width
                let y = (pixel / size.width) * truth.size.height / size.height
                depth[pixel] = truth.depths[index][y * truth.size.width + x]
            }
            let observation = DepthObservation(
                rgb: frame.rgb, size: size, depth: depth, confidence: depth.map { $0 > 0 ? 4 : 0 },
                translation: .zero, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: .zero
            )
            return DepthEstimate(image: MatchImage(frame), depth: observation, window: index,
                                 correction: DepthCorrection(size: size, scale: 1), anchors: [], isAnchored: true)
        }
        guard let first = estimate(from, fromTruthIndex), let second = estimate(to, toTruthIndex),
              let reference = LoopClosureDetector.verify(0, 1, views: [first, second], similarity: 1, config: LoopClosureConfig())
        else { return nil }
        let truthPose = RigidPose(reference.relativeTransform)
        func difference(_ matrix: simd_float4x4) -> (meters: Float, degrees: Float) {
            let delta = truthPose.inverse * RigidPose(matrix)
            return (Float(simd_length(delta.translation)), Float(simd_length(delta.rotationLog) * 180 / .pi))
        }
        let tracked = from.transform.inverse * to.transform
        return (difference(constraint.relativeTransform), difference(tracked), reference.depthScale)
    }
}

extension ScanFusion {
    /// Detects revisits and corrects the registered trajectory. Call after capture
    /// and before final depth refinement or meshing.
    public func closeLoops(config: LoopClosureConfig = LoopClosureConfig()) async -> LoopClosureReport {
        var unique: [Int: DepthEstimate] = [:]
        for view in views {
            if let previous = unique[view.frame.id] {
                if previous.isAnchored && !view.isAnchored { continue }
                if previous.isAnchored == view.isAnchored && previous.anchors.count >= view.anchors.count { continue }
            }
            unique[view.frame.id] = view
        }
        let trajectory = unique.values.sorted { $0.frame.id < $1.frame.id }
        let detection = LoopClosureDetector.detect(in: trajectory, config: config)
        var confirmed: [LoopClosureConstraint] = []
        var unconfirmed: [LoopClosureConstraint] = []
        for loop in detection.loops {
            if LoopClosureDetector.isConfirmed(loop, in: trajectory, config: config) {
                confirmed.append(loop)
            } else {
                unconfirmed.append(loop)
            }
        }
        var applied: PoseGraphResult?
        if !confirmed.isEmpty, !Task.isCancelled {
            let poses = trajectory.map(\.frame.transform)
            let edges = confirmed.map {
                PoseEdge(from: $0.fromIndex, to: $0.toIndex, relativeTransform: $0.relativeTransform,
                         translationWeight: 25, rotationWeight: 25, isLoopClosure: true)
            }
            let result = PoseGraphOptimizer.optimize(poses: poses, edges: edges)
            if !Task.isCancelled, result.initialResidual.isFinite, result.finalResidual < result.initialResidual {
                applyLoopClosure(result.optimizedTransforms, to: trajectory)
                applied = result
            }
        }
        return LoopClosureReport(candidatesChecked: detection.checked, acceptedLoops: confirmed,
                                 unconfirmedLoops: unconfirmed, poseGraph: applied)
    }

}
