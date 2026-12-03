import SwiftUI

/// The full-screen camera with floating, iOS Camera-style controls.
struct CaptureView: View {
    let scan: ScanSession

    var body: some View {
        CaptureViewfinder(scan: scan)
            .overlay(alignment: .top) {
                CaptureTopBar(scan: scan)
            }
            .overlay(alignment: .bottom) {
                CaptureBottomBar(scan: scan)
            }
            .background(.black)
            .modifier(CaptureFeedback(viewCount: scan.viewCount, phase: scan.phase, cameraIssue: scan.cameraIssue))
            .task { scan.runCamera() }
    }
}
