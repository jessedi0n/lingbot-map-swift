import SwiftUI

/// The Library tab: finished scans saved on this iPhone.
struct ScanLibraryView: View {
    let scan: ScanSession
    let setup: ModelSetup
    let library: ScanLibrary
    @State private var arModel: URL?

    var body: some View {
        NavigationStack {
            content
                .navigationTitle("Library")
                .toolbar {
                    ToolbarItem(placement: .topBarTrailing) {
                        RecordingImportButton(scan: scan, setup: setup) {
                            Label("Replay Recording", systemImage: "arrow.counterclockwise")
                        }
                    }
                }
                .navigationDestination(for: SavedScan.self) { saved in
                    SavedScanDetailView(scan: saved, library: library)
                }
                .arQuickLook(item: $arModel)
        }
    }

    @ViewBuilder
    private var content: some View {
        if library.scans.isEmpty {
            ContentUnavailableView(
                "No Scans Yet",
                systemImage: "cube.transparent",
                description: Text("Finished scans appear here. Open one to view it in AR or share its files.")
            )
        } else {
            List {
                ForEach(library.scans) { saved in
                    NavigationLink(value: saved) {
                        ScanLibraryRow(scan: saved, thumbnailURL: library.url(for: saved, artifact: .thumbnail))
                    }
                    .contextMenu { scanActions(for: saved) }
                }
                .onDelete(perform: library.delete)
            }
        }
    }

    @ViewBuilder
    private func scanActions(for saved: SavedScan) -> some View {
        if let url = library.url(for: saved, artifact: .usdz) {
            Button("View in AR", systemImage: "arkit") { arModel = url }
        }
        let items = ScanShareItem.available(for: saved, in: library)
        if !items.isEmpty {
            ScanShareMenu(items: items)
        }
        Divider()
        Button("Delete Scan", systemImage: "trash", role: .destructive) {
            library.delete(saved)
        }
    }
}
