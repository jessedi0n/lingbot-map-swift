import SwiftUI
import UniformTypeIdentifiers

/// Picks a `.lingbotscan` recording and replays it through the reconstruction pipeline.
struct RecordingImportButton<Content: View>: View {
    let scan: ScanSession
    let setup: ModelSetup
    @ViewBuilder let label: () -> Content
    @State private var isImporting = false

    var body: some View {
        Button(action: openImporter, label: label)
            .fileImporter(isPresented: $isImporting, allowedContentTypes: [.data], onCompletion: importRecording)
    }

    private func openImporter() {
        if setup.isReady {
            isImporting = true
        } else {
            setup.isPresented = true
        }
    }

    private func importRecording(_ result: Result<URL, any Error>) {
        switch result {
        case .success(let url): scan.runRecording(from: url)
        case .failure(let error): scan.reportRecordingImportError(error)
        }
    }
}
