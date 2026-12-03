import SwiftUI

/// Close button, centered status pill, and the live 3D preview while recording.
struct CaptureTopBar: View {
    let scan: ScanSession
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isConfirmingDiscard = false

    var body: some View {
        VStack(alignment: .trailing, spacing: 12) {
            controls
            CaptureLivePreview(scan: scan)
        }
        .padding(.horizontal, 16)
        .padding(.top, 8)
        .animation(reduceMotion ? nil : .smooth, value: hasLivePreview)
        .confirmationDialog("Discard this scan?", isPresented: $isConfirmingDiscard, titleVisibility: .visible) {
            Button("Discard Scan", role: .destructive, action: scan.reset)
        } message: {
            Text("The views recorded so far won’t be saved.")
        }
    }

    private var controls: some View {
        ZStack {
            CaptureStatusPill(scan: scan)
                .padding(.horizontal, 56)
            HStack {
                GlassIconButton("Close", systemImage: "xmark", action: close)
                Spacer(minLength: 0)
            }
        }
    }

    private var hasLivePreview: Bool {
        scan.phase == .recording && (scan.cloud ?? scan.fastCloud) != nil
    }

    private func close() {
        if scan.phase == .recording, scan.viewCount > 0 {
            isConfirmingDiscard = true
        } else {
            scan.reset()
        }
    }
}
