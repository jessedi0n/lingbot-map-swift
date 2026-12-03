import SwiftUI

struct CameraPreview: UIViewRepresentable {
    let scan: ScanSession

    func makeCoordinator() -> ScanSession { scan }

    func makeUIView(context: Context) -> CameraPreviewView {
        let view = CameraPreviewView()
        scan.attachPreview(view)
        return view
    }

    func updateUIView(_ uiView: CameraPreviewView, context: Context) {}

    static func dismantleUIView(_ uiView: CameraPreviewView, coordinator: ScanSession) {
        coordinator.detachPreview(uiView)
    }
}
