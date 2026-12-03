import SwiftUI

/// Guidance just above a centered, iOS Camera-style shutter button.
struct CaptureBottomBar: View {
    let scan: ScanSession

    var body: some View {
        VStack(spacing: 20) {
            CaptureGuidance(scan: scan)
            ShutterButton(
                isRecording: scan.phase == .recording,
                canStop: scan.hasUsableFrame,
                action: shutterTapped
            )
            .disabled(scan.phase == .previewing && !scan.hasUsableFrame)
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 12)
    }

    private func shutterTapped() {
        if scan.phase == .previewing {
            scan.beginRecording()
        } else {
            scan.stopOrCancel()
        }
    }
}
