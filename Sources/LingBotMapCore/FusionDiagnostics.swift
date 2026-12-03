/// How well the registered depth estimates agree, for diagnosing misaligned surfaces.
public struct FusionDiagnostics: Sendable {
    public struct Estimate: Sendable {
        public let frameID: Int
        public let window: Int
        public let scale: Float
        public let shift: Float
        public let isAnchored: Bool
        /// Triangulated points that support this estimate's correction.
        public let anchorCount: Int
        /// Median relative depth error at those points.
        public let anchorError: Float?
        /// Median relative depth disagreement with overlapping estimates from other windows.
        public let overlapError: Float?
        /// The network's depth before correction, when requested.
        public let predictedDepth: [Float]?
        /// The corrected metric depth, with zero where confidence is too low, when requested.
        public let correctedDepth: [Float]?
        /// Pixel and triangulated metric depth of each anchor, when requested.
        public let anchors: [(pixel: Int, metric: Float)]?
    }

    public let estimates: [Estimate]
    /// Windows that could not be placed yet.
    public let deferredWindows: Int

    /// Median overlap disagreement over all estimates, the main sign of doubled surfaces.
    public var medianOverlapError: Float? { median(estimates.compactMap(\.overlapError)) }
    public var medianAnchorError: Float? { median(estimates.compactMap(\.anchorError)) }
}

func median(_ values: [Float]) -> Float? {
    guard !values.isEmpty else { return nil }
    return values.sorted()[values.count / 2]
}

extension ScanFusion {
    /// `includeDepth` adds every estimate's depth maps, for comparing them with ground truth.
    public func diagnostics(includeDepth: Bool = false) -> FusionDiagnostics {
        FusionDiagnostics(estimates: views.map { view in
            let anchorErrors = view.anchors.map { abs(view.correction.depth($0.predicted, at: $0.pixel) / $0.metric - 1) }
            let overlaps = Self.neighbors(of: view, in: views).filter { $0.window != view.window }.compactMap { other in
                let errors = view.samples(from: other).map { abs(view.correction.depth($0.predicted, at: $0.pixel) / $0.metric - 1) }
                return errors.count >= 30 ? median(errors) : nil
            }
            return FusionDiagnostics.Estimate(
                frameID: view.frame.id, window: view.window, scale: view.correction.scale, shift: view.correction.shift,
                isAnchored: view.isAnchored, anchorCount: view.anchors.count,
                anchorError: median(anchorErrors), overlapError: median(overlaps),
                predictedDepth: includeDepth ? view.depth.depth : nil,
                correctedDepth: includeDepth ? view.depth.depth.indices.map { view.metricDepth(at: $0) ?? 0 } : nil,
                anchors: includeDepth ? view.anchors.map { ($0.pixel, $0.metric) } : nil
            )
        }, deferredWindows: deferredCount)
    }
}
