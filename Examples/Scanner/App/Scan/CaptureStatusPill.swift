import SwiftUI

/// A compact capsule that hugs its content: engine readiness, or the recording view count.
struct CaptureStatusPill: View {
    let scan: ScanSession

    var body: some View {
        HStack(spacing: 8) {
            if scan.phase == .recording {
                recording
            } else {
                readiness
            }
            #if DEBUG
            if scan.isCapturingGroundTruth {
                groundTruthBadge
            }
            #endif
        }
        .font(.subheadline.weight(.semibold))
        .lineLimit(1)
        .padding(.horizontal, 14)
        .frame(minHeight: 36)
        .glassEffect(in: .capsule)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var recording: some View {
        Circle()
            .fill(.red)
            .frame(width: 8, height: 8)
        Text("\(scan.mappedViewCount) / \(scan.viewCount) views")
            .monospacedDigit()
            .contentTransition(.numericText())
            .accessibilityLabel("Recording. \(scan.mappedViewCount) of \(scan.viewCount) views mapped")
    }

    @ViewBuilder
    private var readiness: some View {
        if scan.isEngineReady {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
            Text("3D Ready")
        } else {
            ProgressView()
                .controlSize(.mini)
            Text("Warming up")
        }
    }

    #if DEBUG
    private var groundTruthBadge: some View {
        Text("LiDAR GT")
            .font(.caption2.weight(.bold))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(.white.opacity(0.18), in: .capsule)
            .accessibilityLabel("Recording LiDAR ground truth")
    }
    #endif
}
