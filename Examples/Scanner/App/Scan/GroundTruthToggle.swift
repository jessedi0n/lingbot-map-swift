#if DEBUG
import SwiftUI

/// Debug-only switch that records an offline LiDAR `.depth` sidecar for benchmarks.
struct GroundTruthToggle: View {
    @Bindable var scan: ScanSession

    var body: some View {
        Toggle(isOn: $scan.recordGroundTruth) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Record LiDAR Ground Truth")
                    .font(.subheadline.weight(.medium))
                Text("Saves a .depth file for offline benchmarks. Reconstruction uses the camera only.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .glassEffect(in: .rect(cornerRadius: 20))
    }
}
#endif
