import Foundation
import LingBotMapCore
import LingBotMapInference
import OSLog

extension ScanSession {
    /// Starts the next piece of work: a streaming frame, a preview window, the detail pass, or the final refinement.
    func schedule() {
        guard reconstruction == nil else { return }
        if !pendingDetail.isEmpty, windows.pendingCount == 0, streamQueue.pendingCount == 0 {
            detailFrames = pendingDetail
            pendingDetail = []
        }
        if phase == .finishing, !reconstructionFailed, detailFrames.count >= ModelInput.framesPerWindow {
            reconstructDetail()
        } else if !reconstructionFailed, let streamingEngine, let frame = streamQueue.next(finishing: phase == .finishing) {
            reconstructStreaming(frame, with: streamingEngine)
        } else if !reconstructionFailed, let window = windows.next(finishing: phase == .finishing) {
            reconstruct(window)
        } else if phase == .finishing {
            finish()
        }
    }

    private func reconstructStreaming(_ frame: ScanFrame, with streamingEngine: StreamingReconstructionEngine) {
        let id = scanID
        let fusion = self.fusion
        isReconstructing = true
        reconstruction = Task { [weak self] in
            do {
                let observation = try await streamingEngine.observe(frame: frame.rgb)
                #if DEBUG
                if SampleScan.isRequested, let metrics = await streamingEngine.lastMetrics {
                    print("Stream frame \(frame.id): \(metrics.summary)")
                }
                #endif
                try Task.checkCancellation()
                guard let self, self.scanID == id, !self.reconstructionFailed else { return }
                self.streamFrames.append(frame)
                self.streamObservations.append(observation)
                if self.streamFrames.count >= ModelInput.framesPerWindow {
                    let windowFrames = Array(self.streamFrames.suffix(ModelInput.framesPerWindow))
                    let windowDepths = Array(self.streamObservations.suffix(ModelInput.framesPerWindow))
                    // Keep at most one live-fusion task in flight: frame N-1's fusion overlaps frame N's
                    // Core ML inference, and awaiting here prevents unbounded backlog if fusion slows down.
                    await self.liveFusion?.value
                    try Task.checkCancellation()
                    guard self.scanID == id, !self.reconstructionFailed else { return }
                    let needsCloud = self.cloud == nil || self.mesh == nil || self.streamFrames.count % 3 == 0
                    self.liveFusion = Task { [weak self] in
                        do {
                            let fusionStarted = ContinuousClock.now
                            let (preview, surface, views) = try await fusion.addLive(
                                frames: windowFrames, depth: windowDepths, includePreview: needsCloud
                            )
                            #if DEBUG
                            if SampleScan.isRequested {
                                print("Stream live mesh: \(surface?.triangleCount ?? 0) triangles in \(fusionStarted.duration(to: .now))")
                            }
                            #endif
                            try Task.checkCancellation()
                            guard let self, self.scanID == id, !self.reconstructionFailed else { return }
                            self.applyLivePreview(preview, surface: surface, mappedViews: views)
                        } catch is CancellationError {
                            return
                        } catch {
                            guard let self, self.scanID == id, !self.reconstructionFailed else { return }
                            self.handlePreviewError(error)
                        }
                    }
                }
            } catch is CancellationError {
                return
            } catch {
                guard let self, self.scanID == id else { return }
                self.handlePreviewError(error)
            }
            guard let self, self.scanID == id else { return }
            self.reconstruction = nil
            self.isReconstructing = false
            self.schedule()
        }
    }

    private func reconstruct(_ frames: [ScanFrame]) {
        let id = scanID
        let (engine, fusion) = (self.engine, self.fusion)
        isReconstructing = true
        reconstruction = Task { [weak self] in
            do {
                let observations = try await engine.observe(frames: frames.map(\.rgb))
                let fusionStarted = ContinuousClock.now
                let (preview, views) = try await fusion.add(frames: frames, depth: observations)
                let surface = try? await fusion.liveMesh()
                #if DEBUG
                if SampleScan.isRequested, let metrics = await engine.lastMetrics {
                    print("Preview window: \(metrics.summary), fusion and live mesh \(fusionStarted.duration(to: .now)), \(surface?.triangleCount ?? 0) triangles")
                }
                #endif
                try Task.checkCancellation()
                guard let self, self.scanID == id else { return }
                self.applyLivePreview(preview, surface: surface, mappedViews: views)
            } catch is CancellationError {
                return
            } catch {
                guard let self, self.scanID == id else { return }
                #if DEBUG
                if SampleScan.isRequested { print("Preview window failed: \(error)") }
                #endif
                self.handlePreviewError(error)
            }
            guard let self, self.scanID == id else { return }
            self.reconstruction = nil
            self.isReconstructing = false
            self.schedule()
        }
    }

    private func applyLivePreview(_ preview: PointCloud?, surface: Mesh?, mappedViews: Int) {
        if let preview { cloud = preview }
        if fastCloud != nil, cloud != nil {
            fastCloud = nil
            featurePreview.reset()
        }
        mesh = surface.flatMap { $0.triangleCount > 0 ? $0 : nil }
        mappedViewCount = mappedViews
    }

    private func handlePreviewError(_ error: any Error) {
        if let reconstructionError = error as? ReconstructionError,
           reconstructionError == .unstableDepth || reconstructionError == .invalidGeometry {
            show(reconstructionError == .unstableDepth ? .lowOverlap : .littleDepth)
        } else {
            reconstructionFailed = true
            self.error = error.localizedDescription
            show(.processingStopped)
        }
    }
}
