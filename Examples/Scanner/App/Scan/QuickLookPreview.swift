import QuickLook
import SwiftUI

extension View {
    /// Presents a local file, such as a `.usdz` scan, in Quick Look. A USDZ opens with
    /// Quick Look's AR and Object modes, so the floor-aligned scan can be placed in the room.
    func arQuickLook(item: Binding<URL?>) -> some View {
        background(QuickLookPreview(item: item))
    }
}

/// Presents `QLPreviewController` full screen from UIKit, so it keeps its own Done button,
/// AR and Object switch, and swipe-to-dismiss.
private struct QuickLookPreview: UIViewControllerRepresentable {
    @Binding var item: URL?

    func makeCoordinator() -> Coordinator {
        Coordinator(item: $item)
    }

    func makeUIViewController(context: Context) -> UIViewController {
        let host = UIViewController()
        host.view.isUserInteractionEnabled = false
        return host
    }

    func updateUIViewController(_ host: UIViewController, context: Context) {
        let coordinator = context.coordinator
        coordinator.item = $item
        let presented = host.presentedViewController as? QLPreviewController
        if let item {
            guard presented == nil, host.presentedViewController == nil, host.view.window != nil else { return }
            coordinator.url = item
            let preview = QLPreviewController()
            preview.dataSource = coordinator
            preview.delegate = coordinator
            preview.modalPresentationStyle = .fullScreen
            host.present(preview, animated: true)
        } else if let presented, !presented.isBeingDismissed {
            presented.dismiss(animated: true)
        }
    }

    static func dismantleUIViewController(_ host: UIViewController, coordinator: Coordinator) {
        host.presentedViewController?.dismiss(animated: false)
    }

    final class Coordinator: NSObject, QLPreviewControllerDataSource, @MainActor QLPreviewControllerDelegate {
        var item: Binding<URL?>
        var url: URL?

        init(item: Binding<URL?>) {
            self.item = item
        }

        func numberOfPreviewItems(in controller: QLPreviewController) -> Int {
            url == nil ? 0 : 1
        }

        func previewController(_ controller: QLPreviewController, previewItemAt index: Int) -> any QLPreviewItem {
            (url ?? URL(filePath: "/")) as NSURL
        }

        func previewControllerDidDismiss(_ controller: QLPreviewController) {
            url = nil
            item.wrappedValue = nil
        }
    }
}
