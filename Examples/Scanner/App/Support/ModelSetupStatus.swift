import LingBotMapInference
import SwiftUI

struct ModelSetupStatus: View {
    let state: ModelSetup.State

    var body: some View {
        switch state {
        case .checking:
            ProgressView("Checking for model")
        case .needed:
            EmptyView()
        case .preparing(let progress):
            if let progress {
                ProgressView(value: progress.fractionCompleted) {
                    Text(title(for: progress.phase))
                } currentValueLabel: {
                    Text(detail(for: progress))
                        .monospacedDigit()
                }
                .accessibilityElement(children: .combine)
            } else {
                ProgressView("Starting download")
            }
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle")
        case .ready:
            Label("Ready to scan", systemImage: "checkmark.circle")
        }
    }

    private func title(for phase: ModelDownloadProgress.Phase) -> LocalizedStringResource {
        switch phase {
        case .downloading: "Downloading model"
        case .verifying: "Verifying download"
        case .extracting: "Extracting model"
        case .compiling(let completed, let total):
            "Compiling stage \(min(completed + 1, total)) of \(total)"
        case .ready: "Ready"
        }
    }

    private func detail(for progress: ModelDownloadProgress) -> String {
        guard progress.phase == .downloading else {
            return progress.fractionCompleted.formatted(.percent.precision(.fractionLength(0)))
        }
        let received = progress.bytesReceived.formatted(.byteCount(style: .file))
        guard let total = progress.totalBytes else { return received }
        return String(localized: "\(received) of \(total.formatted(.byteCount(style: .file)))")
    }
}
