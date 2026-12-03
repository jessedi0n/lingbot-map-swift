import SwiftUI

/// The full-screen capture and result experience, kept out of the tab bar's way.
struct ScanFlowView: View {
    enum Stage {
        case capture
        case result

        init?(_ phase: ScanSession.Phase) {
            switch phase {
            case .previewing, .recording: self = .capture
            case .finishing, .result: self = .result
            case .ready: return nil
            }
        }
    }

    let scan: ScanSession
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// Holds the last stage while the cover dismisses, so it never flashes empty.
    @State private var stage: Stage

    init(scan: ScanSession) {
        self.scan = scan
        _stage = State(initialValue: Stage(scan.phase) ?? .capture)
    }

    var body: some View {
        content
            .preferredColorScheme(.dark)
            .animation(reduceMotion ? nil : .default, value: stage)
            .onChange(of: scan.phase) { _, phase in
                if let next = Stage(phase) { stage = next }
            }
    }

    @ViewBuilder
    private var content: some View {
        switch stage {
        case .capture: CaptureView(scan: scan)
        case .result: ResultView(scan: scan)
        }
    }
}
