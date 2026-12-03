import SwiftUI

struct ScanShareMenu: View {
    let items: [ScanShareItem]

    var body: some View {
        Menu("Share", systemImage: "square.and.arrow.up") {
            ForEach(items) { item in
                ShareLink(item: item.url) { Text(item.title) }
            }
        }
    }
}
