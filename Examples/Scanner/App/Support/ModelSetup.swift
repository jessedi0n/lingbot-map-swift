import LingBotMapInference
import Observation
import UIKit

/// Finds the reconstruction models, or downloads and compiles them once when the app ships without them.
@MainActor
@Observable
final class ModelSetup {
    enum State: Equatable {
        /// Looking for a pack downloaded on an earlier launch.
        case checking
        /// No models yet. The user decides when to download them.
        case needed
        case preparing(ModelDownloadProgress?)
        case failed(String)
        case ready
    }

    private(set) var state: State
    /// Shows the setup sheet.
    var isPresented = false

    /// A pack found in the download cache or installed by `download()`.
    private(set) var downloadedModels: ModelLocation?
    /// An optional cached streaming pack for faster single-frame live preview.
    private(set) var downloadedStreamingModels: ModelLocation?

    var isReady: Bool { state == .ready }

    @ObservationIgnored private let downloader = ModelDownloader()
    @ObservationIgnored private var preparation: Task<Void, Never>?
    @ObservationIgnored private var preparationID = UUID()

    /// Bundled models or a `-modelDirectory` need no setup.
    init() {
        state = ReconstructionEngine.isAvailable(at: LaunchOptions.models) ? .ready : .checking
    }

    /// Uses a cached pack if there is one, and otherwise asks to download the models.
    func check() async {
        if !StreamingReconstructionEngine.isAvailable(at: LaunchOptions.streamingModels) {
            downloadedStreamingModels = await downloader.cachedLocation(for: .streaming)
        }
        guard state == .checking else { return }
        if let location = await downloader.cachedLocation(for: .reconstruction) {
            finish(with: location)
        } else {
            state = .needed
            isPresented = true
        }
    }

    func download() {
        switch state {
        case .needed, .failed: break
        default: return
        }
        let id = UUID()
        preparationID = id
        state = .preparing(nil)
        // Locking the screen would suspend the download and the Core ML compiler.
        UIApplication.shared.isIdleTimerDisabled = true
        preparation = Task { [weak self, downloader] in
            do {
                let location = try await downloader.prepare(.reconstruction) { [weak self] progress in
                    await self?.update(progress, id: id)
                }
                guard let self, self.preparationID == id else { return }
                self.finish(with: location)
            } catch {
                guard let self, self.preparationID == id else { return }
                self.end()
                if error as? ModelDownloadError == .cancelled {
                    self.state = .needed
                } else {
                    self.state = .failed(error.localizedDescription)
                }
            }
        }
    }

    func cancel() {
        guard case .preparing = state else { return }
        // Ignore the cancelled task's last updates; the next download starts clean.
        preparationID = UUID()
        preparation?.cancel()
        end()
        state = .needed
    }

    private func update(_ progress: ModelDownloadProgress, id: UUID) {
        guard preparationID == id, case .preparing = state else { return }
        state = .preparing(progress)
    }

    private func finish(with location: ModelLocation) {
        end()
        downloadedModels = location
        state = .ready
        isPresented = false
    }

    private func end() {
        preparation = nil
        UIApplication.shared.isIdleTimerDisabled = false
    }
}
