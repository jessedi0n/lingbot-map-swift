import SwiftUI

/// The finished scan, or its progress while the final pass runs.
struct ResultView: View {
    let scan: ScanSession
    @State private var display = ResultDisplay.surface
    @State private var arModel: URL?

    var body: some View {
        NavigationStack {
            content
                .background(.black)
                .navigationTitle(scan.phase == .finishing ? "Processing" : "Scan")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { ResultToolbar(scan: scan, arModel: $arModel) }
                .arQuickLook(item: $arModel)
                .onChange(of: scan.phase) { _, _ in
                    display = activeDisplay
                }
        }
    }

    private var activeDisplay: ResultDisplay {
        display.available(hasSurface: scan.mesh != nil, hasSplats: scan.splats != nil)
    }

    @ViewBuilder
    private var content: some View {
        if let cloud = scan.cloud {
            ResultSceneView(cloud: cloud, scan: scan, display: $display, activeDisplay: activeDisplay)
        } else if scan.phase == .finishing {
            FinishingProgressView(scan: scan)
                .padding(20)
                .frame(maxWidth: 360)
                .glassEffect(in: .rect(cornerRadius: 26))
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ContentUnavailableView(
                "Scan Incomplete", systemImage: "exclamationmark.triangle",
                description: Text(scan.error ?? "")
            )
        }
    }
}
