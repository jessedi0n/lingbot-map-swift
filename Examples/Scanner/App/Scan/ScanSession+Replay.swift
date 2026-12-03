import Foundation
import LingBotMapCapture
import LingBotMapCore
import LingBotMapInference

extension ScanSession {
    #if DEBUG
    /// Runs the bundled sample through the same pipeline as a camera scan.
    func runSample() {
        guard phase == .ready else { return }
        reset(releaseModels: true)
        phase = .finishing
        let id = scanID
        reconstruction = Task { [weak self] in
            do {
                guard let self, self.scanID == id else { return }
                let sizes = try await self.modelInputSizes()
                let (preview, detail) = try await SampleScan.frames(previewSize: sizes.preview, detailSize: sizes.detail)
                guard self.scanID == id, !Task.isCancelled else { return }
                if SampleScan.shouldPrepare {
                    ScanFusion.prepareGPU()
                    if let streamingEngine = self.streamingEngine {
                        let prep = try await streamingEngine.prepare()
                        print("Sample scan prepare: \(prep.summary) (total \(prep.total))")
                    } else {
                        let prep = try await self.engine.prepare()
                        print("Sample scan prepare: \(prep.summary) (total \(prep.total))")
                    }
                    guard self.scanID == id else { return }
                    self.isEngineReady = true
                }
                if self.streamingEngine != nil {
                    self.streamQueue.append(contentsOf: preview)
                } else {
                    for frame in preview {
                        self.windows.append(frame)
                        await self.fusion.addImage(frame)
                    }
                }
                self.recording = ScanRecording(preview: preview, detail: detail)
                self.viewCount = preview.count
                // Show the preview windows first, as a camera scan would.
                self.pendingDetail = detail
                self.reconstruction = nil
                self.schedule()
            } catch {
                guard let self, self.scanID == id else { return }
                print("Sample scan failed: \(error)")
                self.fail(error)
            }
        }
    }
    #endif

    /// Replays the saved model inputs without opening the camera. This makes
    /// one capture usable as the same reconstruction benchmark on different phones.
    func runRecording(from url: URL) {
        guard phase == .ready else { return }
        reset()
        phase = .finishing
        let id = scanID
        let hasSecurityScope = url.startAccessingSecurityScopedResource()
        reconstruction = Task { [weak self] in
            defer {
                if hasSecurityScope { url.stopAccessingSecurityScopedResource() }
            }
            do {
                let source = try await Self.readRecording(from: url)
                try Self.validateReplayRecording(source)
                guard let self, self.scanID == id else { return }
                let sizes = try await self.modelInputSizes()
                let recording = try await Self.prepareReplayRecording(source, previewSize: sizes.preview, detailSize: sizes.detail)
                try Task.checkCancellation()
                guard self.scanID == id else { return }
                #if DEBUG
                self.recording = recording
                #endif
                if self.streamingEngine != nil {
                    self.streamQueue.append(contentsOf: recording.preview)
                } else {
                    for frame in recording.preview {
                        self.windows.append(frame)
                        await self.fusion.addImage(frame)
                    }
                }
                self.pendingDetail = recording.detail
                self.viewCount = recording.preview.count
                self.reconstruction = nil
                self.schedule()
            } catch is CancellationError {
                return
            } catch {
                guard let self, self.scanID == id else { return }
                self.reconstruction = nil
                self.phase = .result
                self.error = "Couldn’t replay this scan recording: \(error.localizedDescription)"
            }
        }
    }

    func reportRecordingImportError(_ error: any Error) {
        if let error = error as? CocoaError, error.code == .userCancelled { return }
        self.error = error.localizedDescription
    }

    @concurrent
    private static func readRecording(from url: URL) async throws -> ScanRecording {
        let attributes = try FileManager.default.attributesOfItem(atPath: url.path(percentEncoded: false))
        // 120 views of 224 px + 392 px RGBA model inputs are about 98 MB.
        guard let size = (attributes[.size] as? NSNumber)?.intValue,
              size <= 128_000_000 else {
            throw ReconstructionError.invalidFrame
        }
        return try ScanRecording(data: Data(contentsOf: url))
    }

    @concurrent
    private static func prepareReplayRecording(
        _ recording: ScanRecording, previewSize: FrameSize, detailSize: FrameSize
    ) async throws -> ScanRecording {
        try ScanRecording(
            preview: FrameSampler.replayFrames(recording.preview, alternate: recording.detail, size: previewSize),
            detail: FrameSampler.replayFrames(recording.detail, alternate: recording.preview, size: detailSize)
        )
    }

    private static func validateReplayRecording(_ recording: ScanRecording) throws {
        guard (ModelInput.framesPerWindow...Limits.views).contains(recording.preview.count),
              recording.preview.count == recording.detail.count else {
            throw ReconstructionError.invalidFrame
        }
        for (index, pair) in zip(recording.preview, recording.detail).enumerated() {
            let (preview, detail) = pair
            let previewValues = [preview.intrinsics.x, preview.intrinsics.y, preview.intrinsics.z, preview.intrinsics.w]
            let detailValues = [detail.intrinsics.x, detail.intrinsics.y, detail.intrinsics.z, detail.intrinsics.w]
            let transformValues = [preview.transform.columns.0, preview.transform.columns.1,
                                   preview.transform.columns.2, preview.transform.columns.3]
                .flatMap { [$0.x, $0.y, $0.z, $0.w] }
            guard preview.id == index, detail.id == index,
                  previewValues.allSatisfy(\.isFinite), detailValues.allSatisfy(\.isFinite),
                  preview.intrinsics.x > 0, preview.intrinsics.y > 0,
                  detail.intrinsics.x > 0, detail.intrinsics.y > 0,
                  transformValues.allSatisfy(\.isFinite) else {
                throw ReconstructionError.invalidFrame
            }
        }
    }
}
