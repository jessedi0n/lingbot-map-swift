import SwiftUI

/// The iOS Camera-style shutter: a white ring around a white disc that morphs into a red stop square.
struct ShutterButton: View {
    let isRecording: Bool
    /// False while recording before any usable frame, when the button cancels instead of stopping.
    let canStop: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Color.clear
        }
        .buttonStyle(ShutterStyle(isRecording: isRecording))
        .accessibilityLabel(accessibilityTitle)
        .accessibilityHint(isRecording ? "Stops recording and builds the scan" : "Starts recording the scan")
    }

    private var accessibilityTitle: LocalizedStringKey {
        if !isRecording { return "Record" }
        return canStop ? "Stop" : "Cancel"
    }
}

private struct ShutterStyle: ButtonStyle {
    let isRecording: Bool
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static let diameter: CGFloat = 76
    private static let ringWidth: CGFloat = 4
    private static let discSide: CGFloat = 62
    private static let stopSide: CGFloat = 30

    func makeBody(configuration: Configuration) -> some View {
        ZStack {
            Circle()
                .strokeBorder(.white, lineWidth: Self.ringWidth)
            core(isPressed: configuration.isPressed)
        }
        .frame(width: Self.diameter, height: Self.diameter)
        .contentShape(.circle)
        .shadow(color: .black.opacity(0.25), radius: 6, y: 2)
        .animation(reduceMotion ? nil : .spring(duration: 0.35, bounce: 0.25), value: isRecording)
        .animation(reduceMotion ? nil : .snappy(duration: 0.15), value: configuration.isPressed)
    }

    private func core(isPressed: Bool) -> some View {
        let side = isRecording ? Self.stopSide : Self.discSide
        return RoundedRectangle(cornerRadius: isRecording ? 8 : side / 2, style: .continuous)
            .fill(isRecording ? Color.red : Color.white)
            .frame(width: side, height: side)
            .scaleEffect(isPressed ? 0.88 : 1)
            .opacity(isEnabled ? 1 : 0.4)
    }
}
