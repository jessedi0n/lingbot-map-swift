import SwiftUI
import UIKit

struct SavedScanThumbnail: View {
    let url: URL?
    @State private var image: UIImage?

    var body: some View {
        Color.secondary.opacity(0.10)
            .overlay {
                if let image {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFill()
                } else {
                    Image(systemName: "cube.transparent")
                        .font(.title2)
                        .foregroundStyle(.secondary)
                }
            }
            .clipped()
            .accessibilityHidden(true)
            .task(id: url) {
                image = await Self.loadImage(at: url)
            }
    }

    @concurrent
    private static func loadImage(at url: URL?) async -> UIImage? {
        guard let url else { return nil }
        return UIImage(contentsOfFile: url.path(percentEncoded: false))?.preparingForDisplay()
    }
}
