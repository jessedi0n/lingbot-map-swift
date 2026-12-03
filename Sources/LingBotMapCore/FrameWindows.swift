/// Groups captured views into windows of three neighboring views for the model.
///
/// While the model keeps up, each window starts at the last view of the previous one, so the
/// shared view puts both in the same frame. While scanning, views can arrive faster than the
/// model runs. Then the next live window moves on to the newest views, but skips at most
/// `maximumLiveGap` views after the last mapped one, so the preview stays close to the camera
/// without leaving a stretch of the scan out. Every view is still kept for the detail pass,
/// which reconstructs all of them.
public struct FrameWindows: Sendable {
    /// Accepted views are at least 7 cm apart, so their neighbors still see what two skipped views saw.
    public static let defaultMaximumLiveGap = 2

    /// The most views a live window skips after the last mapped view.
    public let maximumLiveGap: Int
    private var frames: [ScanFrame] = []
    /// Index of the last view of the previous window.
    private var last: Int?

    public init(maximumLiveGap: Int = Self.defaultMaximumLiveGap) {
        self.maximumLiveGap = max(maximumLiveGap, 0)
    }

    /// Overlapping windows over a finished capture, including its last views.
    public static func covering(_ frames: [ScanFrame]) -> [[ScanFrame]] {
        var windows = Self()
        for frame in frames { windows.append(frame) }
        var result: [[ScanFrame]] = []
        while let window = windows.next(finishing: true) { result.append(window) }
        return result
    }

    /// Windows that use each view once, except where the last window reaches back to fill up.
    public static func disjoint(_ frames: [ScanFrame]) -> [[ScanFrame]] {
        let size = ModelInput.framesPerWindow
        guard frames.count >= size else { return [] }
        return stride(from: 0, to: frames.count, by: size).map { start in
            let first = min(start, frames.count - size)
            return Array(frames[first..<(first + size)])
        }
    }

    /// Captured views after the last window.
    public var backlog: Int {
        frames.count - (last.map { $0 + 1 } ?? 0)
    }

    /// Number of overlapping windows that would cover the backlog.
    public var pendingCount: Int {
        max(frames.count - 1 - (last ?? 0), 0) / 2
    }

    /// Adds a captured view.
    public mutating func append(_ frame: ScanFrame) {
        frames.append(frame)
    }

    /// Returns the next window to reconstruct, or nil until enough new views arrived.
    ///
    /// A window that starts at the last view of the previous one waits for two new views. While
    /// scanning (`finishing: false`) and three or more views behind, the window takes the newest
    /// neighboring views instead, skipping at most `maximumLiveGap` views. When finishing, every
    /// window shares a view with the previous one, and the last reaches back to include a single
    /// remaining view.
    public mutating func next(finishing: Bool) -> [ScanFrame]? {
        let size = ModelInput.framesPerWindow
        let newest = frames.count - 1
        let start: Int
        if let last {
            let behind = newest - last
            if behind == size - 1 || finishing && behind >= size - 1 {
                start = last
            } else if behind >= size {
                start = min(newest - (size - 1), last + 1 + maximumLiveGap)
            } else if finishing, behind == 1 {
                start = last - 1
            } else {
                return nil
            }
        } else {
            guard newest >= size - 1 else { return nil }
            start = 0
        }
        last = start + size - 1
        return Array(frames[start..<(start + size)])
    }
}

/// Feeds captured views one at a time to `StreamingReconstructionEngine` with bounded catch-up.
///
/// While streaming keeps up with capture, every view is returned in order. When views arrive
/// faster than the streaming engine runs, live mode (`finishing: false`) skips at most
/// `maximumLiveGap` stale views per step so the live preview stays close to the camera without
/// leaving long unmapped stretches. Every view is still kept separately for the detail pass.
public struct StreamingQueue: Sendable {
    public static let defaultMaximumLiveGap = 2

    /// Maximum number of queued views skipped in one catch-up step while scanning.
    public let maximumLiveGap: Int
    private var frames: [ScanFrame] = []
    private var hasDequeued = false

    public init(maximumLiveGap: Int = Self.defaultMaximumLiveGap) {
        self.maximumLiveGap = max(maximumLiveGap, 0)
    }

    /// Queued views not yet handed to the streaming engine.
    public var pendingCount: Int {
        frames.count
    }

    public mutating func append(_ frame: ScanFrame) {
        frames.append(frame)
    }

    public mutating func append(contentsOf newFrames: [ScanFrame]) {
        frames.append(contentsOf: newFrames)
    }

    /// Returns the next frame to stream, skipping stale frames within `maximumLiveGap` while live scanning.
    /// Frame 0 (the anchor/scale frame) is never skipped.
    public mutating func next(finishing: Bool) -> ScanFrame? {
        guard !frames.isEmpty else { return nil }
        let pick: Int
        if !finishing, hasDequeued, frames.count > 1 {
            pick = min(frames.count - 1, maximumLiveGap)
        } else {
            pick = 0
        }
        let frame = frames[pick]
        frames.removeFirst(pick + 1)
        hasDequeued = true
        return frame
    }
}
