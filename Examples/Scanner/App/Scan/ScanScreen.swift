import SwiftUI
import UIKit

/// Owns the app state: the Scan and Library tabs, with capture and results presented full screen.
struct ScanScreen: View {
    @Environment(\.scenePhase) private var scenePhase
    @State private var scan = ScanSession()
    @State private var setup = ModelSetup()
    @State private var library = ScanLibrary()

    var body: some View {
        AppTabView(scan: scan, setup: setup, library: library)
            .fullScreenCover(isPresented: scanFlowBinding(isActive: scan.phase != .ready)) {
                ScanFlowView(scan: scan)
            }
            .sheet(isPresented: $setup.isPresented) {
                ModelSetupView(setup: setup)
            }
            .sensoryFeedback(.success, trigger: scan.phase) { _, phase in phase == .result }
            .onChange(of: scenePhase) { _, phase in
                if phase == .background { scan.handleBackground() }
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                scan.handleMemoryWarning()
            }
            .onChange(of: setup.isReady, installDownloadedModels)
            .onChange(of: setup.downloadedStreamingModels != nil, installDownloadedStreamingModels)
            .task { await prepare() }
    }

    /// The capture and result flow stays up for every phase except `.ready`.
    private func scanFlowBinding(isActive: Bool) -> Binding<Bool> {
        Binding {
            isActive
        } set: { [scan] isPresented in
            if !isPresented, scan.phase != .ready { scan.reset() }
        }
    }

    private func prepare() async {
        scan.library = library
        await library.load()
        await setup.check()
        if let models = setup.downloadedModels { scan.useModels(models) }
        if let streaming = setup.downloadedStreamingModels { scan.useStreamingModels(streaming) }
        #if DEBUG
        if SampleScan.isRequested, setup.isReady { scan.runSample() }
        #endif
    }

    private func installDownloadedModels(_ wasReady: Bool, _ isReady: Bool) {
        if isReady, let models = setup.downloadedModels { scan.useModels(models) }
    }

    private func installDownloadedStreamingModels(_ hadStreaming: Bool, _ hasStreaming: Bool) {
        if hasStreaming, let models = setup.downloadedStreamingModels { scan.useStreamingModels(models) }
    }
}
