import ARKit
import Accessibility
import AVFoundation
import LingBotMapCapture
import LingBotMapCore
import LingBotMapInference
import OSLog
import UIKit
import os
import simd

extension ScanSession {
    func attachPreview(_ view: CameraPreviewView) {
        preview = view
    }

    func detachPreview(_ view: CameraPreviewView) {
        guard preview === view else { return }
        preview = nil
    }

    func runCamera() {
        guard phase == .previewing || phase == .recording, watchdog == nil else { return }
        let id = scanID
        let events = ARSessionEvents { [weak self] frame in
            guard let self, self.scanID == id,
                  self.phase == .previewing || self.phase == .recording,
                  !self.isInterrupted else { return }
            self.receive(frame)
        } onFailure: { [weak self] message, permissionDenied in
            guard let self, self.scanID == id,
                  self.phase == .previewing || self.phase == .recording else { return }
            self.handleCameraFailure(message, permissionDenied: permissionDenied)
        } onInterruption: { [weak self] interrupted in
            guard let self, self.scanID == id,
                  self.phase == .previewing || self.phase == .recording else { return }
            self.handleInterruption(interrupted)
        }
        self.events = events
        session.delegateQueue = .main
        session.delegate = events

        // Compile Metal TSDF shaders off the critical path so mid-scan live mesh rebuilds don't stall.
        ScanFusion.prepareGPU()

        // Wait for any pending cleanup from reset() so it cannot clear freshly warmed models.
        // A failure resurfaces with the first real scan frame.
        let cleanup = modelCleanup
        modelCleanup = nil
        captureSizes = nil
        preloading = Task { [weak self, engine, streamingEngine] in
            await cleanup?.value
            guard !Task.isCancelled else { return }
            do {
                guard let self, self.scanID == id else { return }
                let sizes = try await self.modelInputSizes()
                guard !Task.isCancelled, self.scanID == id else { return }
                self.captureSizes = sizes
            } catch {
                guard let self, self.scanID == id, !Task.isCancelled else { return }
                self.preloading = nil
                self.fail(error)
                return
            }
            let ready: Bool
            if let streamingEngine {
                if await streamingEngine.isPrepared {
                    await streamingEngine.reset()
                    ready = true
                } else {
                    _ = try? await streamingEngine.prepare()
                    ready = await streamingEngine.isPrepared
                }
            } else {
                if await engine.isPrepared {
                    ready = true
                } else {
                    _ = try? await engine.prepare()
                    ready = await engine.isPrepared
                }
            }
            guard !Task.isCancelled, let self, self.scanID == id else { return }
            self.isEngineReady = ready
            self.preloading = nil
            if self.phase == .previewing, self.isTrackingReady, self.hasUsableFrame, self.cameraIssue == nil {
                self.show(ready ? .readyToScan : .preparingPreview)
            }
        }
        runSession(resettingTracking: true)
        watchdog = Task { [weak self] in
            var deadline = ContinuousClock.now.advanced(by: .seconds(15))
            while !Task.isCancelled {
                guard let self, self.scanID == id, self.watchCamera(deadline: &deadline) else { return }
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
    }

    func retryCamera() {
        guard phase == .previewing || phase == .recording, watchdog != nil, !isInterrupted else { return }
        logger.notice("Retrying camera")
        session.pause()
        clearCameraState()
        // Leave startup time before reporting another stall.
        lastCameraArrival = ContinuousClock.now.advanced(by: .seconds(3))
        show(.reconnecting)
        // Accepted views share one coordinate system, so keep it once they exist.
        runSession(resettingTracking: viewCount == 0)
    }

    private func runSession(resettingTracking: Bool) {
        let configuration = ARWorldTrackingConfiguration()
        configuration.isAutoFocusEnabled = true
        #if DEBUG
        if isCapturingGroundTruth {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        #endif
        // A paused session can still hold a frame from the previous run.
        lastCameraTimestamp = max(lastCameraTimestamp, session.currentFrame?.timestamp ?? -.infinity)
        if resettingTracking {
            sampling?.cancel()
            sampling = nil
            mapper.reset()
            featurePreview.reset()
            fastCloud = nil
            lastFastPreviewTimestamp = -.infinity
        }
        session.run(configuration, options: resettingTracking ? [.resetTracking, .removeExistingAnchors] : [])
    }

    /// Reports stalls and startup failures. Returns false when the scan should stop watching.
    private func watchCamera(deadline: inout ContinuousClock.Instant) -> Bool {
        guard phase == .previewing || phase == .recording else { return false }
        if !isInterrupted, cameraIssue != .stalled,
           let arrival = lastCameraArrival, arrival.duration(to: .now) > .seconds(2) {
            clearCameraState()
            setCameraIssue(.stalled)
            show(.cameraPaused)
        }
        guard !hasCameraFrame else { return true }
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        if status == .denied || status == .restricted {
            failForCameraPermission()
            return false
        }
        // The permission prompt and interruptions may last indefinitely.
        if isInterrupted || status == .notDetermined {
            deadline = ContinuousClock.now.advanced(by: .seconds(15))
        } else if ContinuousClock.now >= deadline {
            fail(ScanSessionError.cameraStartup)
            return false
        }
        return true
    }

    private func handleCameraFailure(_ message: String, permissionDenied: Bool) {
        if permissionDenied {
            failForCameraPermission()
            return
        }
        logger.error("Camera failed: \(message, privacy: .public)")
        if phase == .recording, hasUsableFrame {
            error = message
            stop()
        } else {
            reset()
            error = message
        }
    }

    private func handleInterruption(_ interrupted: Bool) {
        isInterrupted = interrupted
        clearCameraState()
        lastCameraArrival = hasCameraFrame ? .now : nil
        if !interrupted, viewCount == 0 {
            runSession(resettingTracking: true)
        }
        show(interrupted ? .cameraInterrupted : .reconnecting)
    }

    private func clearCameraState() {
        clock.markGap()
        blackFrames = BlackFrameMonitor()
        setCameraIssue(nil)
    }

    private func receive(_ frame: ARFrame) {
        guard frame.timestamp > lastCameraTimestamp else { return }
        lastCameraTimestamp = frame.timestamp
        lastCameraArrival = .now
        let image = CVReadOnlyPixelBuffer(unsafeBuffer: frame.capturedImage)
        let rotation = viewRotation()
        if let preview {
            preview.present(image, timestamp: frame.timestamp, rotation: rotation)
            if !isPreviewVisible, preview.isDisplayingVideo { isPreviewVisible = true }
        }
        if !hasCameraFrame { hasCameraFrame = true }

        let isBlack = FrameBrightness(image)?.isNearlyBlack ?? false
        blackFrames.observe(isBlack: isBlack, at: frame.timestamp)
        switch blackFrames.state {
        case .checking:
            clock.markGap()
            setCameraIssue(nil)
            isTrackingReady = false
            show(.checkingCamera)
            return
        case .black:
            clock.markGap()
            setCameraIssue(.black)
            isTrackingReady = false
            show(.cameraBlack)
            return
        case .usable:
            setCameraIssue(nil)
            if !hasUsableFrame { hasUsableFrame = true }
        }

        if phase == .previewing {
            guard !isBlack else {
                isTrackingReady = false
                return
            }
            let tracking = isTracking(frame.camera.trackingState)
            isTrackingReady = tracking
            if tracking {
                show(isEngineReady ? .readyToScan : .preparingPreview)
            }
            return
        }

        let time = clock.advance(to: frame.timestamp)
        record(image, at: time, rotation: rotation)
        if time >= Limits.duration || shouldStopForDeviceBudget() {
            stop()
            return
        }
        // A brief black frame stays in the video but must not become a view.
        guard !isBlack else {
            isTrackingReady = false
            return
        }
        let tracking = isTracking(frame.camera.trackingState)
        isTrackingReady = tracking
        guard tracking, !reconstructionFailed else { return }
        let sharpness = FrameSharpness(image)?.score
        if let sharpness { sharpnessGate.observe(sharpness) }
        if cloud == nil,
           let started = recordingStartedAt,
           started.duration(to: .now) >= Limits.placeholderDelay {
            updateFastPreview(from: frame, rotation: rotation)
        }
        guard sampling == nil, frame.timestamp - lastAcceptedTimestamp >= Limits.viewInterval else { return }
        guard hasMovedEnough(to: frame.camera.transform) else {
            show(.moveSideways)
            return
        }
        if let sharpness, !sharpnessGate.shouldAccept(sharpness, at: frame.timestamp) {
            return
        }
        accept(frame, image: image, rotation: rotation)
    }

    private func updateFastPreview(from frame: ARFrame, rotation: CGFloat) {
        guard let rawPoints = frame.rawFeaturePoints?.points, !rawPoints.isEmpty else { return }
        mapper.anchorIfNeeded(cameraTransform: frame.camera.transform, rotationDegrees: Double(rotation))
        featurePreview.add(rawPoints.compactMap { mapper.scenePoint(from: $0) })
        guard frame.timestamp - lastFastPreviewTimestamp >= 0.1 else { return }
        lastFastPreviewTimestamp = frame.timestamp
        if let rough = featurePreview.makePointCloud() {
            fastCloud = rough
        }
    }

    /// The clockwise rotation that shows the camera image upright. Matches what
    /// `ARSession.viewRotationAngle` reports on iOS 27 and later.
    private func viewRotation() -> Double {
        switch preview?.window?.windowScene?.effectiveGeometry.interfaceOrientation {
        case .landscapeLeft: 0
        case .landscapeRight: 180
        case .portraitUpsideDown: 270
        case .portrait, .unknown, .none: 90
        @unknown default: 90
        }
    }

    private func isTracking(_ state: ARCamera.TrackingState) -> Bool {
        switch state {
        case .normal: return true
        case .limited(.initializing): show(.needsTexture)
        case .limited(.insufficientFeatures): show(.needsLight)
        case .limited(.excessiveMotion): show(.tooFast)
        case .limited(.relocalizing): show(.relocalizing)
        default: show(.waitingForTracking)
        }
        return false
    }

    private func shouldStopForDeviceBudget() -> Bool {
        guard viewCount >= ModelInput.framesPerWindow else { return false }
        if ProcessInfo.processInfo.thermalState == .critical {
            logger.notice("Stopping capture early at \(self.viewCount, privacy: .public) views due to critical thermal state")
            return true
        }
        let free = Int(os_proc_available_memory())
        if free > 0, free < Limits.minimumFreeMemory {
            logger.notice("Stopping capture early at \(self.viewCount, privacy: .public) views with \(free / 1_048_576, privacy: .public) MB free")
            return true
        }
        return false
    }

    private func hasMovedEnough(to transform: simd_float4x4) -> Bool {
        guard let last = lastAcceptedTransform else { return true }
        let translation = simd_length(transform.columns.3 - last.columns.3)
        let facing = simd_dot(transform.columns.2, last.columns.2)
        var spacing = facing > 0.82 ? Limits.spacing.straight : Limits.spacing.turning
        // Space views out further while the model is behind or the device is getting warm.
        if max(windows.backlog, streamQueue.pendingCount) >= 3 { spacing *= 1.5 }
        if ProcessInfo.processInfo.thermalState == .serious { spacing *= 1.35 }
        return translation >= spacing
    }

    private func record(_ image: CVReadOnlyPixelBuffer, at time: Double, rotation: CGFloat) {
        if videoRecording == nil { beginRecording(rotation: Double(rotation)) }
        // The preview can use the full camera rate while encoding stays near 30 fps.
        guard time - lastVideoTimestamp >= 1.0 / 30 - 0.001 else { return }
        lastVideoTimestamp = time
        videoFrames?.yield(VideoFrame(buffer: image, timestamp: time))
    }

    private func beginRecording(rotation: Double) {
        let id = scanID
        let (frames, continuation) = AsyncStream.makeStream(of: VideoFrame.self, bufferingPolicy: .bufferingNewest(3))
        videoFrames = continuation
        videoRecording = Task { [weak self] in
            do {
                guard let url = try await VideoRecorder().record(frames, rotation: rotation) else { return }
                guard let self, self.scanID == id, !Task.isCancelled else {
                    try? FileManager.default.removeItem(at: url)
                    return
                }
                self.videoURL = url
            } catch {
                guard !(error is CancellationError), let self, self.scanID == id else { return }
                self.logger.error("Recording failed: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    /// Converts the frame for the model and records its pose in scene coordinates.
    private func accept(_ frame: ARFrame, image: CVReadOnlyPixelBuffer, rotation: CGFloat) {
        let (width, height) = image.withUnsafeBuffer {
            (Float(CVPixelBufferGetWidth($0)), Float(CVPixelBufferGetHeight($0)))
        }
        guard let sizes = captureSizes, width > 0, height > 0 else { return }
        let placement = mapper.place(
            cameraTransform: frame.camera.transform, intrinsics: frame.camera.intrinsics,
            imageSize: SIMD2(width, height), rotationDegrees: Double(rotation), size: sizes.preview
        )
        let (transform, intrinsics, orientation) = (placement.transform, placement.intrinsics, placement.orientation)

        let detailIntrinsics: SIMD4<Float>
        if sizes.preview.isSquare, sizes.detail.isSquare {
            detailIntrinsics = sizes.detail.croppingIntrinsics(
                intrinsics, from: SIMD2(Float(sizes.preview.width), Float(sizes.preview.height))
            )
        } else {
            detailIntrinsics = mapper.place(
                cameraTransform: frame.camera.transform, intrinsics: frame.camera.intrinsics,
                imageSize: SIMD2(width, height), rotationDegrees: Double(rotation), size: sizes.detail
            ).intrinsics
        }
        let longEdge = max(sizes.detail.width, sizes.detail.height)
        let keyframeScale = max(1, (1024 + longEdge - 1) / longEdge)
        let keyframeSize = sizes.detail.isSquare ? FrameSize(square: 1024)
            : FrameSize(width: sizes.detail.width * keyframeScale, height: sizes.detail.height * keyframeScale)
        let timestamp = frame.timestamp
        let worldTransform = frame.camera.transform
        let id = scanID
        let frameID = viewCount
        let sampler = self.sampler
        #if DEBUG
        let captureGroundTruth = isCapturingGroundTruth
        let depthSize = sizes.detail.isSquare ? FrameSize(square: GroundTruthDepth.defaultSide)
            : FrameSize(width: sizes.detail.width / 2, height: sizes.detail.height / 2)
        if captureGroundTruth, groundTruthDepth.depths.isEmpty {
            groundTruthDepth = GroundTruthDepth(size: depthSize)
        }
        let depthBuffer: CVReadOnlyPixelBuffer? = if captureGroundTruth, let depthMap = frame.sceneDepth?.depthMap {
            CVReadOnlyPixelBuffer(unsafeBuffer: depthMap)
        } else { nil }
        let confidenceBuffer: CVReadOnlyPixelBuffer? = if captureGroundTruth, let confidenceMap = frame.sceneDepth?.confidenceMap {
            CVReadOnlyPixelBuffer(unsafeBuffer: confidenceMap)
        } else { nil }
        #endif
        sampling = Task { [weak self] in
            do {
                async let previewPixels = sampler.sample(image, orientation: orientation, size: sizes.preview)
                async let detailPixels = sampler.sample(image, orientation: orientation, size: sizes.detail)
                async let encodedKeyframe = try? sampler.sampleKeyframe(image, frameID: frameID, orientation: orientation, size: keyframeSize)
                #if DEBUG
                async let sampledDepth: [Float]? = {
                    guard let depthBuffer else { return nil }
                    return try? await sampler.sampleDepth(depthBuffer, confidence: confidenceBuffer, orientation: orientation, size: depthSize)
                }()
                let (rgb, detail, keyframe, depth) = (try await previewPixels, try await detailPixels, await encodedKeyframe, await sampledDepth)
                #else
                let (rgb, detail, keyframe) = (try await previewPixels, try await detailPixels, await encodedKeyframe)
                #endif
                guard let self, self.scanID == id, !Task.isCancelled, self.phase == .recording else { return }
                let view = ScanFrame(id: self.viewCount, rgb: rgb, size: sizes.preview, transform: transform, intrinsics: intrinsics)
                self.sampling = nil
                let detailView = ScanFrame(id: view.id, rgb: detail, size: sizes.detail, transform: transform, intrinsics: detailIntrinsics)
                // Live preview (windowed or streaming) can skip views to stay close to the camera;
                // fusion still triangulates against every accepted view.
                let fusion = self.fusion
                Task { await fusion.addImage(view) }
                if self.streamingEngine != nil {
                    self.streamQueue.append(view)
                } else {
                    self.windows.append(view)
                }
                self.detailFrames.append(detailView)
                if let keyframe { self.keyframes.append(keyframe) }
                #if DEBUG
                self.recording.preview.append(view)
                self.recording.detail.append(detailView)
                if captureGroundTruth {
                    self.groundTruthDepth.depths.append(
                        depth ?? [Float](repeating: 0, count: depthSize.pixelCount)
                    )
                }
                #endif
                self.viewCount += 1
                self.lastAcceptedTransform = worldTransform
                self.lastAcceptedTimestamp = timestamp
                self.show(.keepMoving)
                self.schedule()
                if self.viewCount >= Limits.views { self.stop() }
            } catch {
                guard let self, self.scanID == id, !Task.isCancelled else { return }
                self.sampling = nil
                self.lastAcceptedTimestamp = timestamp
                self.show(.frameUnreadable)
                self.logger.error("Frame conversion failed: \(error.localizedDescription, privacy: .public)")
            }
        }
    }

    /// Assigning only on change keeps the per-frame path from invalidating the view.
    func show(_ hint: CaptureHint) {
        if self.hint != hint { self.hint = hint }
    }

    private func setCameraIssue(_ issue: CameraIssue?) {
        guard cameraIssue != issue else { return }
        cameraIssue = issue
        switch issue {
        case .black:
            logger.error("Camera is delivering black frames")
            AccessibilityNotification.Announcement(String(localized: "Camera image is black")).post()
        case .stalled:
            logger.error("Camera stopped delivering frames")
            AccessibilityNotification.Announcement(String(localized: "Camera paused")).post()
        case nil:
            logger.notice("Camera issue cleared")
        }
    }
}
