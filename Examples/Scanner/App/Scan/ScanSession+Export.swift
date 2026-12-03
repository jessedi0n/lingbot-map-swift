import Foundation
import LingBotMapCore
import OSLog

extension ScanSession {
    func publish(
        _ result: PointCloud, mesh: Mesh?, textured: TexturedMesh? = nil, splats: GaussianSplatCloud? = nil, id: UUID
    ) async {
        cloud = result
        self.mesh = mesh.flatMap { $0.triangleCount > 0 ? $0 : nil }
        self.texturedMesh = textured.flatMap { $0.mesh.triangleCount > 0 ? $0 : nil }
        self.splats = splats.flatMap { $0.isEmpty ? nil : $0 }

        // Wait for the camera movie writer and allocate the final folder before exposing URLs,
        // so files are written straight to their permanent paths and never move under Quick Look or Share.
        await videoRecording?.value
        guard scanID == id, !Task.isCancelled else { return }

        let name = "Scan-\(Date.now.formatted(.iso8601.year().month().day().time(includingFractionalSeconds: false).timeSeparator(.omitted)))"
        var shouldPersist = library != nil
        #if DEBUG
        if SampleScan.isRequested { shouldPersist = false }
        #endif
        let libraryID = UUID()
        let directory: URL
        if shouldPersist, let library, let folder = await library.prepareDirectory(for: libraryID) {
            directory = folder
        } else {
            shouldPersist = false
            directory = URL.temporaryDirectory
        }
        guard scanID == id, !Task.isCancelled else {
            if shouldPersist { library?.removeUnfinishedDirectory(for: libraryID) }
            return
        }

        if shouldPersist, let tempVideo = videoURL {
            let finalVideo = directory.appending(path: "\(name).mov")
            if let moved = await Self.moveFile(from: tempVideo, to: finalVideo) {
                guard scanID == id, !Task.isCancelled else {
                    library?.removeUnfinishedDirectory(for: libraryID)
                    return
                }
                videoURL = moved
            }
        }

        phase = .result

        if let textured = self.texturedMesh {
            usdzURL = await exportFile(named: "\(name).usdz", in: directory, label: "USDZ", id: id) { url in
                try textured.writeUSDZ(to: url)
            }
        }
        pointCloudURL = await exportFile(named: "\(name).ply", in: directory, label: "PLY", id: id) { url in
            try result.plyData().write(to: url, options: .atomic)
        }
        if let splats = self.splats {
            splatURL = await exportFile(named: "\(name).splat", in: directory, label: "Splat", id: id) { url in
                try splats.splatData().write(to: url, options: .atomic)
            }
        }
        if let mesh = self.mesh {
            meshURL = await exportFile(named: "\(name)-mesh.ply", in: directory, label: "Mesh", id: id) { url in
                try mesh.plyData().write(to: url, options: .atomic)
            }
        }
        if !recording.preview.isEmpty {
            let recording = self.recording
            recordingURL = await exportFile(named: "\(name).lingbotscan", in: directory, label: "Recording", id: id) { url in
                try recording.data().write(to: url, options: .atomic)
            }
            #if DEBUG
            if recordingURL != nil,
               groundTruthDepth.depths.count == recording.detail.count,
               groundTruthDepth.hasValidDepth {
                let groundTruth = self.groundTruthDepth
                groundTruthURL = await exportFile(named: "\(name).depth", in: directory, label: "GroundTruth", id: id) { url in
                    try groundTruth.data().write(to: url, options: .atomic)
                }
            }
            #endif
        }
        guard scanID == id, !Task.isCancelled else {
            if shouldPersist { library?.removeUnfinishedDirectory(for: libraryID) }
            return
        }
        if shouldPersist, let library,
           usdzURL != nil || splatURL != nil || meshURL != nil || pointCloudURL != nil {
            let thumbnail = keyframes.isEmpty ? nil : keyframes[keyframes.count / 2]
            let triangleCount = (self.texturedMesh?.mesh ?? self.mesh)?.triangleCount ?? 0
            await library.finalize(
                id: libraryID,
                filePrefix: name,
                cloud: result,
                triangleCount: triangleCount,
                splatCount: self.splats?.count ?? 0,
                hasUSDZ: usdzURL != nil,
                hasSplat: splatURL != nil,
                hasMesh: meshURL != nil,
                hasPointCloud: pointCloudURL != nil,
                hasVideo: videoURL != nil,
                hasRecording: recordingURL != nil,
                hasGroundTruth: groundTruthURL != nil,
                thumbnailKeyframe: thumbnail
            )
        } else if shouldPersist {
            library?.removeUnfinishedDirectory(for: libraryID)
        }
        guard scanID == id else { return }
        reconstruction = nil
        logger.notice("Finished scan with \(result.points.count, privacy: .public) points")
        #if DEBUG
        // Lets automated sample runs read the result from the console.
        if SampleScan.isRequested {
            print("Sample scan finished: \(result.points.count) points, \(self.mesh?.triangleCount ?? 0) triangles, \(self.splats?.count ?? 0) splats")
        }
        #endif
    }

    private func exportFile(
        named filename: String, in directory: URL, label: String, id: UUID, writer: @escaping @Sendable (URL) throws -> Void
    ) async -> URL? {
        guard scanID == id, !Task.isCancelled else { return nil }
        let url = directory.appending(path: filename)
        do {
            try await Self.writeFile { try writer(url) }
            guard scanID == id, !Task.isCancelled else {
                try? FileManager.default.removeItem(at: url)
                return nil
            }
            return url
        } catch {
            logger.error("\(label, privacy: .public) export failed: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    @concurrent
    private static func writeFile(_ body: @Sendable () throws -> Void) async throws {
        try body()
    }

    @concurrent
    private static func moveFile(from source: URL, to destination: URL) async -> URL? {
        let files = FileManager.default
        guard files.fileExists(atPath: source.path(percentEncoded: false)) else { return nil }
        do {
            try files.moveItem(at: source, to: destination)
            return destination
        } catch {
            do {
                try files.copyItem(at: source, to: destination)
                try? files.removeItem(at: source)
                return destination
            } catch {
                return nil
            }
        }
    }
}
