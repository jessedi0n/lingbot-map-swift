import SwiftUI

/// A floating pill with one short instruction, or a compact card while the camera has a problem.
struct CaptureGuidance: View {
    let scan: ScanSession
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Group {
            if let issue = scan.cameraIssue {
                CameraIssueNotice(issue: issue, retry: scan.retryCamera)
            } else {
                hint
            }
        }
        .frame(maxWidth: 360)
        .animation(reduceMotion ? nil : .smooth, value: scan.cameraIssue)
    }

    private var hint: some View {
        Text(guidance)
            .font(.subheadline.weight(.medium))
            .multilineTextAlignment(.center)
            .lineLimit(3)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            .glassEffect(in: .rect(cornerRadius: 20))
            .contentTransition(.opacity)
            .accessibilityAddTraits(.updatesFrequently)
    }

    private var guidance: LocalizedStringResource {
        if scan.phase == .recording, scan.isReconstructing, scan.cloud == nil {
            return scan.isEngineReady ? "Building the 3D preview" : "Preparing live 3D engine…"
        }
        return scan.hint.text
    }
}
