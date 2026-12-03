import SwiftUI

/// A saved scan's thumbnail, capture date, size, and geometry count.
struct ScanLibraryRow: View {
    let scan: SavedScan
    let thumbnailURL: URL?

    var body: some View {
        HStack(spacing: 14) {
            SavedScanThumbnail(url: thumbnailURL)
                .frame(width: 64, height: 64)
                .clipShape(.rect(cornerRadius: 14, style: .continuous))
            VStack(alignment: .leading, spacing: 3) {
                Text(scan.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .font(.headline)
                Text(scan.dimensionsLabel)
                    .font(.subheadline)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                Text(geometryCount)
                    .font(.footnote)
                    .monospacedDigit()
                    .foregroundStyle(.tertiary)
            }
        }
        .padding(.vertical, 4)
        .accessibilityElement(children: .combine)
    }

    private var geometryCount: LocalizedStringKey {
        if scan.triangleCount > 0 { return "\(scan.triangleCount.formatted()) triangles" }
        return "\(scan.pointCount.formatted()) points"
    }
}
