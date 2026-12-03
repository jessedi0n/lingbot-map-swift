import SwiftUI

/// The edge-to-edge camera image.
struct CaptureViewfinder: View {
    let scan: ScanSession

    var body: some View {
        CameraPreview(scan: scan)
            .ignoresSafeArea()
            .accessibilityHidden(true)
            .overlay {
                if !scan.isPreviewVisible {
                    startingIndicator
                }
            }
    }

    private var startingIndicator: some View {
        HStack(spacing: 10) {
            ProgressView()
                .controlSize(.small)
            Text("Starting camera")
                .font(.subheadline.weight(.medium))
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .glassEffect(in: .capsule)
        .accessibilityElement(children: .combine)
    }
}
