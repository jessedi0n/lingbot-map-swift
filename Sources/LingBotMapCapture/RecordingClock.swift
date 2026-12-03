/// Recording time that advances only while usable camera frames arrive.
public struct RecordingClock: Sendable {
    public private(set) var duration = 0.0
    private var lastTimestamp: Double?
    private var hasGap = false

    public init() {}

    public mutating func advance(to timestamp: Double) -> Double {
        if let lastTimestamp {
            duration += hasGap ? 1.0 / 30 : max(0, timestamp - lastTimestamp)
        }
        lastTimestamp = timestamp
        hasGap = false
        return duration
    }

    public mutating func markGap() {
        hasGap = true
    }
}
