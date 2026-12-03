import simd

/// Maps one view’s predicted depth to meters along its ARKit camera rays.
struct DepthCorrection: Sendable {
    struct Sample: Sendable {
        let pixel: Int
        let predicted: Float
        let metric: Float
        var weight: Float = 1
    }

    let size: FrameSize
    var scale: Float
    var shift: Float = 0
    /// Change in scale from the image center to its right and bottom edges.
    var tilt = SIMD2<Float>.zero

    init(size: FrameSize, scale: Float, shift: Float = 0, tilt: SIMD2<Float> = .zero) {
        self.size = size
        self.scale = scale
        self.shift = shift
        self.tilt = tilt
    }

    init(side: Int, scale: Float, shift: Float = 0, tilt: SIMD2<Float> = .zero) {
        self.init(size: FrameSize(square: side), scale: scale, shift: shift, tilt: tilt)
    }

    func depth(_ predicted: Float, at pixel: Int) -> Float {
        predicted * (scale + simd_dot(tilt, offset(pixel))) + shift
    }

    func offset(_ pixel: Int) -> SIMD2<Float> {
        SIMD2(Float(pixel % size.width) / (Float(size.width) / 2) - 1,
              Float(pixel / size.width) / (Float(size.height) / 2) - 1)
    }

    /// Finds the scale and shift most samples agree on. Returns nil without a clear consensus.
    static func consensus(_ samples: [Sample], minimum: Int, side: Int) -> (correction: Self, inliers: Int)? {
        consensus(samples, minimum: minimum, size: FrameSize(square: side))
    }

    static func consensus(_ samples: [Sample], minimum: Int, size: FrameSize) -> (correction: Self, inliers: Int)? {
        guard samples.count >= minimum else { return nil }
        let tolerance: Float = 0.06
        func support(_ candidate: Self) -> Int {
            samples.count { abs(candidate.scale * $0.predicted + candidate.shift - $0.metric) <= tolerance * $0.metric }
        }
        let ratios = samples.map { $0.metric / $0.predicted }.sorted()
        var best = Self(size: size, scale: ratios[ratios.count / 2])
        var inliers = support(best)
        for step in 1..<64 {
            let candidate = Self(size: size, scale: ratios[step * ratios.count / 64])
            let count = support(candidate)
            if count > inliers { (best, inliers) = (candidate, count) }
        }
        // A shift has to explain clearly more samples than a scale alone.
        let required = inliers + max(4, inliers / 12)
        let typical = samples.map(\.predicted).sorted()[samples.count / 2]
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func next() -> Int {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Int((state >> 33) % UInt64(samples.count))
        }
        for _ in 0..<300 {
            let first = samples[next()], second = samples[next()]
            guard abs(second.predicted - first.predicted) > 0.15 * typical else { continue }
            let scale = (second.metric - first.metric) / (second.predicted - first.predicted)
            let candidate = Self(size: size, scale: scale, shift: first.metric - scale * first.predicted)
            guard scale > 0, abs(candidate.shift) < 0.6 * scale * typical else { continue }
            let count = support(candidate)
            if count >= required, count > inliers { (best, inliers) = (candidate, count) }
        }
        guard inliers >= minimum, inliers * 10 >= samples.count * 4 else { return nil }
        return (best, inliers)
    }

    /// Robust least squares around this correction. Sparse or one-sided support stays near it.
    func refined(with samples: [Sample], prior strength: Float = 12) -> Self {
        guard !samples.isEmpty, scale > 0 else { return self }
        // Express all parameters as relative depth changes so one prior fits every scene scale.
        let typical = samples.map { depth($0.predicted, at: $0.pixel) }.sorted()[samples.count / 2]
        guard typical > 0 else { return self }
        var current = self
        for _ in 0..<5 {
            var normal = simd_float4x4(diagonal: strength * SIMD4(1, 4, 4, 4))
            let change = SIMD4(current.scale / scale - 1, (current.shift - shift) / typical,
                               (current.tilt.x - tilt.x) / scale, (current.tilt.y - tilt.y) / scale)
            var target = -strength * SIMD4(1, 4, 4, 4) * change
            for sample in samples {
                let error = (sample.metric - current.depth(sample.predicted, at: sample.pixel)) / sample.metric
                let relative = error / 0.025
                let weight = sample.weight / ((1 + relative * relative) * (1 + relative * relative))
                let unit = scale * sample.predicted / sample.metric
                let offset = offset(sample.pixel)
                let row = SIMD4(unit, typical / sample.metric, unit * offset.x, unit * offset.y)
                normal += simd_float4x4(columns: (weight * row.x * row, weight * row.y * row,
                                                  weight * row.z * row, weight * row.w * row))
                target += weight * error * row
            }
            let step = normal.inverse * target
            guard step.x.isFinite, step.y.isFinite, step.z.isFinite, step.w.isFinite else { return self }
            current.scale += step.x * scale
            current.shift += step.y * typical
            current.tilt += SIMD2(step.z, step.w) * scale
        }
        // A correction that folds or inverts depth is worse than the one it would replace.
        guard current.scale > 0.4 * scale, current.scale < 2.5 * scale,
              abs(current.tilt.x) + abs(current.tilt.y) < 0.5 * current.scale else { return self }
        return current
    }
}
