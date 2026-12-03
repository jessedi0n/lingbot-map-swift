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
                // The engine keeps at most two windows' attention features in memory, overlaps one
                // window's Neural Engine stages with another's GPU stages, and hands over each window
                // in order while later windows still run, so registration overlaps inference.
                let size = try await engine.detailSize()
                try await engine.observe(
                    windows: windows.map { $0.map(\.rgb) }, size: size
                ) { [weak self] completed, total in
                    await self?.updateDetailProgress(Double(completed) / Double(max(total, 1)), id: id)
                } onWindow: { index, observations in
                    try await fusion.register(frames: windows[index], depth: observations)
                }
                #if DEBUG
                if SampleScan.isRequested, let metrics = await engine.lastMetrics { print("Detail inference: \(metrics.summary)") }
                #endif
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
