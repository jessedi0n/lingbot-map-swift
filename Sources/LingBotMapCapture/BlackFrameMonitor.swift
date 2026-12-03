/// Debounces per-frame darkness so a brief flash doesn't interrupt a scan.
public struct BlackFrameMonitor: Sendable {
    public enum State: Sendable {
        case checking
        case usable
        case black
    }

    public private(set) var state: State = .checking
    private var blackSince: Double?
    private var usableFrames = 0

    public init() {}

    /// Updates `state` from the latest frame's darkness check and camera timestamp.
    public mutating func observe(isBlack: Bool, at timestamp: Double) {
        if isBlack {
            usableFrames = 0
            let start = blackSince ?? timestamp
            blackSince = start
            if timestamp - start >= 1 { state = .black }
        } else {
            blackSince = nil
            usableFrames = min(usableFrames + 1, 3)
            if usableFrames == 3 { state = .usable }
        }
    }
}
