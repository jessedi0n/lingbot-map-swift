import Foundation
import LingBotMapCore
import LingBotMapInference
import OSLog

extension ScanSession {
    /// Reconstructs every captured view at the detail size. If that fails,
    /// finishing continues with the preview windows.
    func reconstructDetail() {
        let id = scanID
        let engine = self.engine
        let streamingEngine = self.streamingEngine
        let previewFusion = self.fusion
        let pendingLiveFusion = self.liveFusion
        self.liveFusion = nil
        let keyframes = self.keyframes
        let windows = FrameWindows.disjoint(detailFrames)
        detailFrames = []
        detailProgress = 0
        reconstruction = Task { [weak self] in
            do {
                let started = ContinuousClock.now
                // Let the single in-flight live-fusion task finish cleanly so previewFusion stays consistent
                // if detail fails and falls back to finish(), then release streaming models & live TSDF cache.
                await pendingLiveFusion?.value
                await streamingEngine?.releaseModels()
                await previewFusion.releaseLiveSurface()
                await MainActor.run { [weak self] in
                    if let self, self.scanID == id { self.isEngineReady = false }
                }
                let fusion = ScanFusion()
                // Two windows at a time keep the attention features within memory.
                // Overlap CPU registration of batch N with GPU inference of batch N+1.
                let batchSize = 2
                var pendingRegistration: Task<Void, Error>?
                defer { pendingRegistration?.cancel() }
                for start in stride(from: 0, to: windows.count, by: batchSize) {
                    let batch = Array(windows[start..<min(start + batchSize, windows.count)])
                    let observations = try await engine.observe(
                        windows: batch.map { $0.map(\.rgb) }, side: ModelInput.detailSide
                    ) { [weak self] completed, total in
                        let done = Double(start) + Double(batch.count) * Double(completed) / Double(max(total, 1))
                        await self?.updateDetailProgress(done / Double(windows.count), id: id)
                    }
                    #if DEBUG
                    if SampleScan.isRequested, let metrics = await engine.lastMetrics { print("Detail batch: \(metrics.summary)") }
                    #endif
                    try await pendingRegistration?.value
                    pendingRegistration = Task {
                        for (frames, depth) in zip(batch, observations) {
                            try await fusion.register(frames: frames, depth: depth)
                        }
                    }
                }
                try await pendingRegistration?.value
                await engine.releaseModels()
                let result = try await fusion.refine()
                let surfacesStart = ContinuousClock.now
                let (mesh, textured, splats) = await Self.finalSurfaces(of: fusion, keyframes: keyframes)
                let surfacesTime = surfacesStart.duration(to: .now)
                try Task.checkCancellation()
                guard let self, self.scanID == id else { return }
                self.logger.notice("Detail pass \(started.duration(to: .now), privacy: .public), \(result.points.count, privacy: .public) points")
                #if DEBUG
                if SampleScan.isRequested {
                    print("Detail pass: \(started.duration(to: .now)), \(result.points.count) points")
                    let atlas = textured.map { "\($0.textureWidth)x\($0.textureHeight)" } ?? "none"
                    print("Textured atlas (\(atlas)) and Gaussian splats (\(splats?.count ?? 0)): \(surfacesTime)")
                }
                #endif
                self.detailProgress = nil
                await self.publish(result, mesh: mesh, textured: textured, splats: splats, id: id)
            } catch is CancellationError {
                return
            } catch {
                await engine.releaseModels()
                guard let self, self.scanID == id, !Task.isCancelled else { return }
                self.logger.error("Detail pass failed: \(error.localizedDescription, privacy: .public)")
                #if DEBUG
                if SampleScan.isRequested { print("Detail pass failed: \(error)") }
                #endif
                self.detailProgress = nil
                self.reconstruction = nil
                self.schedule()
            }
        }
    }

    private func updateDetailProgress(_ value: Double, id: UUID) {
        guard scanID == id, detailProgress != nil else { return }
        detailProgress = value
    }

    /// Refines the preview windows when the detail pass was not possible.
    func finish() {
        guard viewCount >= ModelInput.framesPerWindow, cloud != nil || !reconstructionFailed else {
            if error == nil {
                error = viewCount < ModelInput.framesPerWindow
                    ? ScanSessionError.tooFewViews.localizedDescription
                    : ReconstructionError.unstableDepth.localizedDescription
            }
            phase = .result
            #if DEBUG
            if SampleScan.isRequested { print("Sample scan failed: \(error ?? "")") }
            #endif
            return
        }
        let id = scanID
        let (engine, fusion) = (self.engine, self.fusion)
        let pendingLiveFusion = self.liveFusion
        self.liveFusion = nil
        let keyframes = self.keyframes
        reconstruction = Task { [weak self] in
            do {
                await pendingLiveFusion?.value
                await engine.releaseModels()
                await MainActor.run { [weak self] in
                    if let self, self.scanID == id { self.isEngineReady = false }
                }
                let result = try await fusion.refine()
                let (mesh, textured, splats) = await Self.finalSurfaces(of: fusion, keyframes: keyframes)
                try Task.checkCancellation()
                guard let self, self.scanID == id else { return }
                await self.publish(result, mesh: mesh, textured: textured, splats: splats, id: id)
            } catch is CancellationError {
                return
            } catch {
                guard let self, self.scanID == id else { return }
                self.reconstruction = nil
                self.phase = .result
                if self.error == nil {
                    self.error = self.cloud == nil
                        ? ReconstructionError.unstableDepth.localizedDescription
                        : String(localized: "The final refinement couldn’t finish. The preview and video are still available.")
                }
            }
        }
    }

    /// The textured mesh, plain mesh, and Gaussian splats of a refined scan, decoding the keyframes once
    /// for both. If texturing fails, the plain mesh and the splats are still built on their own.
    private static func finalSurfaces(
        of fusion: ScanFusion, keyframes: [KeyframeImage]
    ) async -> (mesh: Mesh?, textured: TexturedMesh?, splats: GaussianSplatCloud?) {
        if let result = try? await fusion.finalSurfaces(keyframes: keyframes) {
            return (result.mesh, result.textured, result.splats)
        }
        return (try? await fusion.mesh(), nil, try? await fusion.gaussianSplats(keyframes: keyframes))
    }
}
