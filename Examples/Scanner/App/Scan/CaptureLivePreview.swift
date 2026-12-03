import LingBotMapRendering
import SwiftUI

/// A small inset of the live 3D reconstruction while recording.
struct CaptureLivePreview: View {
    let scan: ScanSession
    @Environment(\.verticalSizeClass) private var verticalSizeClass

    var body: some View {
        if scan.phase == .recording, let cloud = scan.cloud ?? scan.fastCloud {
            PointCloudViewer(cloud: cloud, mesh: scan.cloud != nil ? scan.mesh : nil)
                .frame(width: side, height: side)
                .clipShape(.rect(cornerRadius: 22, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 22, style: .continuous)
                        .strokeBorder(.white.opacity(0.18), lineWidth: 1)
                        .allowsHitTesting(false)
                }
                .shadow(color: .black.opacity(0.3), radius: 10, y: 4)
                .transition(.scale(scale: 0.85, anchor: .topTrailing).combined(with: .opacity))
                .accessibilityLabel("Live 3D preview")
        }
    }

    private var side: CGFloat { verticalSizeClass == .compact ? 104 : 136 }
}
