import SwiftUI

/// Close on the leading edge; View in AR and Share on the trailing edge once the scan is done.
struct ResultToolbar: ToolbarContent {
    let scan: ScanSession
    @Binding var arModel: URL?

    var body: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Button(closeTitle, systemImage: "xmark", role: .cancel, action: scan.reset)
        }

        if scan.phase == .result {
            if let url = scan.usdzURL {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("View in AR", systemImage: "arkit") { arModel = url }
                }
            }
            let items = ScanShareItem.available(from: scan)
            if !items.isEmpty {
                ToolbarItem(placement: .topBarTrailing) {
                    ScanShareMenu(items: items)
                }
            }
        }
    }

    private var closeTitle: LocalizedStringKey {
        scan.phase == .finishing ? "Cancel" : "Close"
    }
}
