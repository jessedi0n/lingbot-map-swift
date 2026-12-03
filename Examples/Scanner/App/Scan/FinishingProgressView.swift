import SwiftUI

/// Progress of the final detail pass, sized to sit in a compact floating bar.
struct FinishingProgressView: View {
    let scan: ScanSession

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let value = scan.detailProgress {
                ProgressView(value: value) {
                    Text("Building the detailed scan")
                        .font(.subheadline.weight(.medium))
                }
                Text("Keep the app open. Long scans take over a minute.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else {
                HStack(spacing: 10) {
                    ProgressView()
                    Text(scan.isReconstructing || scan.hasPendingWindows ? "Mapping views" : "Refining surfaces")
                        .font(.subheadline.weight(.medium))
                }
            }
        }
        .accessibilityElement(children: .combine)
    }
}
