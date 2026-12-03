import SwiftUI

/// A compact card shown above the shutter only while the camera image can't be used.
struct CameraIssueNotice: View {
    let issue: CameraIssue
    let retry: () -> Void

    var body: some View {
        VStack(spacing: 10) {
            VStack(spacing: 4) {
                Label(title, systemImage: "exclamationmark.triangle.fill")
                    .font(.subheadline.weight(.semibold))
                    .symbolRenderingMode(.multicolor)
                    .accessibilityAddTraits(.isHeader)
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Button("Retry Camera", systemImage: "arrow.clockwise", action: retry)
                .font(.subheadline.weight(.semibold))
                .buttonStyle(.glass)
        }
        .multilineTextAlignment(.center)
        .padding(.horizontal, 18)
        .padding(.vertical, 14)
        .glassEffect(in: .rect(cornerRadius: 24))
        .accessibilityElement(children: .contain)
    }

    private var title: LocalizedStringKey {
        issue == .black ? "Camera image is black" : "Camera paused"
    }

    private var message: LocalizedStringKey {
        switch issue {
        case .black: "Uncover the lens and aim at a well-lit area. Scanning resumes when the camera can see again."
        case .stalled: "The camera stopped sending frames. Close other camera apps and try again."
        }
    }
}
