import CoreML
import CryptoKit
import Darwin
import Foundation

/// A LingBot-Map Core ML export distributed as a ZIP archive.
public enum ModelPack: String, Sendable, CaseIterable {
    /// The LingBot-Map v1 Core ML bundle (11 stages: 224 px `MLState` live streaming + 392 px detail pass).
    case reconstruction
    /// Standalone single-frame streaming export (optional).
    case streaming

    public var manifestFileName: String {
        switch self {
        case .reconstruction: "ReconstructionStages.json"
        case .streaming: "StreamingStages.json"
        }
    }

    public var defaultArchiveURL: URL {
        let name = switch self {
        case .reconstruction: "LingBotMapV1.zip"
        case .streaming: "StreamingModels.zip"
        }
        let release = URL(string: "https://github.com/jessedi0n/lingbot-map-swift/releases/download/models-v1/")!
        return release.appending(component: name)
    }

    public var defaultChecksumURL: URL {
        defaultArchiveURL.appendingPathExtension("sha256")
    }
}

public struct ModelDownloadProgress: Sendable, Equatable {
    public enum Phase: Sendable, Equatable {
        case downloading
        case verifying
        case extracting
        case compiling(completed: Int, total: Int)
        case ready
    }

    public let phase: Phase
    public let fractionCompleted: Double
    public let bytesReceived: Int64
    public let totalBytes: Int64?
}

public enum ModelDownloadError: Error, LocalizedError, Sendable, Equatable {
    case httpStatus(Int)
    case checksumMismatch(expected: String, actual: String)
    case invalidArchive(String)
    case missingManifest(String)
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .httpStatus(let status):
            "The model download server returned HTTP \(status)."
        case .checksumMismatch(let expected, let actual):
            "The model archive SHA-256 checksum does not match (expected \(expected), received \(actual))."
        case .invalidArchive(let reason):
            "The model archive is invalid: \(reason)"
        case .missingManifest(let name):
            "The model archive does not contain \(name)."
        case .cancelled:
            "Model preparation was cancelled."
        }
    }
}

/// Downloads models to a persistent cache and publishes each pack after all stages are ready.
public actor ModelDownloader {
    private let cacheDirectory: URL
    private let session: URLSession
    private var cacheGenerations: [ModelPack: UInt64] = [:]
    /// Waiters queued behind an in-flight preparation for the same pack so concurrent callers don't double-download.
    private var activePreparations: [ModelPack: [(id: UUID, continuation: CheckedContinuation<Void, Never>)]] = [:]

    /// A supplied cache directory is the parent of the individual pack directories.
    public init(cacheDirectory: URL? = nil, session: URLSession = .shared) {
        self.cacheDirectory = cacheDirectory ?? URL.applicationSupportDirectory.appending(component: "LingBotMapModels")
        self.session = session
    }

    /// Returns the cached pack if its manifest and all of its compiled stage directories exist.
    public func cachedLocation(for pack: ModelPack) -> ModelLocation? {
        let directory = cacheDirectory.appending(component: pack.rawValue, directoryHint: .isDirectory)
        guard let names = try? pack.stageNames(in: directory),
              names.allSatisfy({ directory.appending(component: "\($0).mlmodelc").isModelDirectory }) else {
            return nil
        }
        return .directory(directory)
    }

    /// Clears the requested packs and prevents in-flight preparations from repopulating them.
    public func clearCache(for pack: ModelPack? = nil) throws {
        for pack in pack.map({ [$0] }) ?? ModelPack.allCases {
            let directory = cacheDirectory.appending(component: pack.rawValue, directoryHint: .isDirectory)
            do {
                try FileManager.default.removeItem(at: directory)
            } catch let error as CocoaError where error.code == .fileNoSuchFile {
                // A missing pack is already clear.
            }
            cacheGenerations[pack, default: 0] &+= 1
        }
    }

    /// Returns a cached pack or installs it from the supplied URL. The default release is
    /// verified against its published SHA-256 file unless a checksum is supplied. Pass a checksum
    /// explicitly to verify a custom archive. Progress callbacks run in order.
    public func prepare(
        _ pack: ModelPack = .reconstruction,
        archiveURL: URL? = nil,
        expectedSHA256: String? = nil,
        progress: (@Sendable (ModelDownloadProgress) async -> Void)? = nil
    ) async throws -> ModelLocation {
        do {
            try await acquirePreparationSlot(for: pack)
            defer { releasePreparationSlot(for: pack) }

            try Task.checkCancellation()
            if let cached = cachedLocation(for: pack) {
                await progress?(ModelDownloadProgress(phase: .ready, fractionCompleted: 1, bytesReceived: 0, totalBytes: nil))
                return cached
            }

            let generation = cacheGenerations[pack, default: 0]
            let files = FileManager.default
            try files.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
            let working = try files.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                        appropriateFor: cacheDirectory, create: true)
            defer { try? files.removeItem(at: working) }

            let archive = working.appending(component: "models.zip")
            let counts = try await download(archiveURL ?? pack.defaultArchiveURL, to: archive, progress: progress)

            func report(_ phase: ModelDownloadProgress.Phase, _ fraction: Double) async throws {
                try Task.checkCancellation()
                guard cacheGenerations[pack, default: 0] == generation else { throw ModelDownloadError.cancelled }
                await progress?(ModelDownloadProgress(phase: phase, fractionCompleted: fraction,
                                                      bytesReceived: counts.received, totalBytes: counts.total))
                try Task.checkCancellation()
                guard cacheGenerations[pack, default: 0] == generation else { throw ModelDownloadError.cancelled }
            }

            if expectedSHA256 != nil || archiveURL == nil {
                try await report(.verifying, 0.65)
                let expected: String
                if let expectedSHA256 {
                    expected = expectedSHA256
                } else {
                    expected = try await fetchChecksum(for: pack)
                }
                try await Self.verifySHA256(of: archive, expected: expected)
            }

            try await report(.extracting, 0.70)
            let extracted = working.appending(component: "extracted")
            try await ModelArchive.extract(archive, to: extracted)
            try files.removeItem(at: archive)

            let source = try pack.manifestDirectory(in: extracted)
            let stages = try pack.stageNames(in: source)
            let models = try files.contentsOfDirectory(at: source, includingPropertiesForKeys: [.isDirectoryKey],
                                                       options: .skipsHiddenFiles)
                .filter { ["mlmodelc", "mlpackage"].contains($0.pathExtension) && $0.isModelDirectory }
            let precompiled = Set(models.filter { $0.pathExtension == "mlmodelc" }.map(\.lastPathComponent))
            let inputs = models.filter {
                $0.pathExtension == "mlmodelc" || !precompiled.contains($0.compiledModelName)
            }.sorted { $0.lastPathComponent < $1.lastPathComponent }
            let names = Set(inputs.map(\.compiledModelName))
            for stage in stages where !names.contains("\(stage).mlmodelc") {
                throw ModelDownloadError.invalidArchive("Missing Core ML stage \(stage).")
            }

            var compiled = working.appending(component: "compiled", directoryHint: .isDirectory)
            try files.createDirectory(at: compiled, withIntermediateDirectories: false)
            var resources = URLResourceValues()
            resources.isExcludedFromBackup = true
            try compiled.setResourceValues(resources)
            try files.copyItem(at: source.appending(component: pack.manifestFileName),
                               to: compiled.appending(component: pack.manifestFileName))
            // Copy companion StreamingStages.json when present alongside ReconstructionStages.json.
            let companion = ModelPack.streaming.manifestFileName
            if pack == .reconstruction {
                let companionSource = source.appending(component: companion)
                if files.fileExists(atPath: companionSource.path(percentEncoded: false)) {
                    try files.copyItem(at: companionSource, to: compiled.appending(component: companion))
                }
            }

            try await report(.compiling(completed: 0, total: inputs.count), 0.80)
            for (index, input) in inputs.enumerated() {
                let destination = compiled.appending(component: input.compiledModelName, directoryHint: .isDirectory)
                if input.pathExtension == "mlmodelc" {
                    try files.moveItem(at: input, to: destination)
                } else {
                    let result = try await MLModel.compileModel(at: input)
                    defer { try? files.removeItem(at: result) }
                    try Task.checkCancellation()
                    try files.moveItem(at: result, to: destination)
                }
                let done = index + 1
                try await report(.compiling(completed: done, total: inputs.count), 0.80 + 0.19 * Double(done) / Double(inputs.count))
            }

            // Another caller may have installed the pack while this one was preparing it.
            let location: ModelLocation
            if let cached = cachedLocation(for: pack) {
                location = cached
            } else {
                let destination = cacheDirectory.appending(component: pack.rawValue, directoryHint: .isDirectory)
                try Self.publish(compiled, at: destination)
                location = .directory(destination)
            }
            await progress?(ModelDownloadProgress(phase: .ready, fractionCompleted: 1,
                                                  bytesReceived: counts.received, totalBytes: counts.total))
            return location
        } catch {
            if Task.isCancelled || error is CancellationError || (error as? URLError)?.code == .cancelled {
                throw ModelDownloadError.cancelled
            }
            throw error
        }
    }

    private typealias Counts = (received: Int64, total: Int64?)

    /// Serializes concurrent preparations for the same pack so a second caller reuses the first's cached result.
    private func acquirePreparationSlot(for pack: ModelPack) async throws {
        while activePreparations[pack] != nil {
            try Task.checkCancellation()
            let waiterID = UUID()
            await withTaskCancellationHandler {
                await withCheckedContinuation { continuation in
                    if activePreparations[pack] != nil {
                        activePreparations[pack, default: []].append((waiterID, continuation))
                    } else {
                        continuation.resume()
                    }
                }
            } onCancel: {
                Task { await self.cancelWaiter(waiterID, for: pack) }
            }
            try Task.checkCancellation()
        }
        activePreparations[pack] = []
    }

    private func cancelWaiter(_ id: UUID, for pack: ModelPack) {
        guard var waiters = activePreparations[pack],
              let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        activePreparations[pack] = waiters
        waiter.continuation.resume()
    }

    private func releasePreparationSlot(for pack: ModelPack) {
        let waiters = activePreparations.removeValue(forKey: pack) ?? []
        for waiter in waiters {
            waiter.continuation.resume()
        }
    }

    private func download(
        _ url: URL, to archive: URL, progress: (@Sendable (ModelDownloadProgress) async -> Void)?
    ) async throws -> Counts {
        let startingBytes = url.isFileURL ? try url.resourceValues(forKeys: [.fileSizeKey]).fileSize.map(Int64.init) : nil
        await progress?(Self.downloadProgress(received: 0, total: startingBytes))
        try Task.checkCancellation()

        let counts: Counts
        if url.isFileURL {
            let received = try await Self.copyArchive(url, to: archive, total: startingBytes, progress: progress)
            counts = (received, startingBytes)
        } else {
            let (tasks, continuation) = AsyncStream<URLSessionTask>.makeStream(bufferingPolicy: .bufferingNewest(1))
            counts = try await withThrowingTaskGroup(of: Void.self) { group in
                if let progress {
                    group.addTask {
                        for await task in tasks {
                            var previous: ModelDownloadProgress?
                            while !Task.isCancelled, task.state != .completed {
                                let expected = task.countOfBytesExpectedToReceive
                                let update = Self.downloadProgress(received: task.countOfBytesReceived,
                                                                   total: expected < 0 ? nil : expected)
                                if update.bytesReceived > 0, update != previous {
                                    await progress(update)
                                    previous = update
                                }
                                try? await Task.sleep(for: .milliseconds(150))
                            }
                        }
                    }
                }
                defer { continuation.finish() }

                let delegate = progress == nil ? nil : DownloadDelegate(tasks: continuation)
                let (temporary, response) = try await session.download(from: url, delegate: delegate)
                defer { try? FileManager.default.removeItem(at: temporary) }
                try Self.checkHTTP(response)
                try FileManager.default.moveItem(at: temporary, to: archive)
                let received = try archive.resourceValues(forKeys: [.fileSizeKey]).fileSize.map(Int64.init) ?? 0
                let total = response.expectedContentLength
                return (received, total < 0 ? nil : total)
            }
        }

        await progress?(ModelDownloadProgress(phase: .downloading, fractionCompleted: 0.65,
                                              bytesReceived: counts.received, totalBytes: counts.total))
        return counts
    }

    @concurrent
    private static func copyArchive(
        _ source: URL, to destination: URL, total: Int64?,
        progress: (@Sendable (ModelDownloadProgress) async -> Void)?
    ) async throws -> Int64 {
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        let output = try ModelArchive.createFile(at: destination)
        defer { try? output.close() }
        var received: Int64 = 0
        var lastUpdate: Int64 = 0
        while let chunk = try input.read(upToCount: ModelArchive.chunkSize), !chunk.isEmpty {
            try Task.checkCancellation()
            try output.write(contentsOf: chunk)
            received += Int64(chunk.count)
            if let progress, received - lastUpdate >= 4 * Int64(ModelArchive.chunkSize) {
                await progress(downloadProgress(received: received, total: total))
                lastUpdate = received
            }
        }
        try output.close()
        return received
    }

    private static func downloadProgress(received: Int64, total: Int64?) -> ModelDownloadProgress {
        let fraction = total.flatMap { $0 > 0 ? min(1, Double(received) / Double($0)) * 0.65 : nil } ?? 0
        return ModelDownloadProgress(phase: .downloading, fractionCompleted: fraction,
                                     bytesReceived: received, totalBytes: total)
    }

    private final class DownloadDelegate: NSObject, URLSessionTaskDelegate {
        let tasks: AsyncStream<URLSessionTask>.Continuation

        init(tasks: AsyncStream<URLSessionTask>.Continuation) {
            self.tasks = tasks
        }

        // Async downloads deliver the file through their return value. Use the
        // live task's counters for progress on the caller's URLSession.
        func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
            tasks.yield(task)
        }
    }

    private func fetchChecksum(for pack: ModelPack) async throws -> String {
        let (bytes, response) = try await session.bytes(from: pack.defaultChecksumURL)
        try Self.checkHTTP(response)
        var checksum = Data()
        for try await byte in bytes {
            guard checksum.count < 4096 else {
                throw ModelDownloadError.invalidArchive("The SHA-256 checksum file is too large.")
            }
            checksum.append(byte)
        }
        return String(decoding: checksum, as: UTF8.self)
    }

    private static func checkHTTP(_ response: URLResponse) throws {
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            throw ModelDownloadError.httpStatus(http.statusCode)
        }
    }

    @concurrent
    static func verifySHA256(of archive: URL, expected: String) async throws {
        let expected = expected.split(whereSeparator: \.isWhitespace).first?.lowercased() ?? ""
        let file = try FileHandle(forReadingFrom: archive)
        defer { try? file.close() }
        var hash = SHA256()
        while let chunk = try file.read(upToCount: ModelArchive.chunkSize), !chunk.isEmpty {
            try Task.checkCancellation()
            hash.update(data: chunk)
        }
        try Task.checkCancellation()
        let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
        guard actual == expected else {
            throw ModelDownloadError.checksumMismatch(expected: expected, actual: actual)
        }
    }

    private static func publish(_ compiled: URL, at destination: URL) throws {
        try compiled.withUnsafeFileSystemRepresentation { source in
            try destination.withUnsafeFileSystemRepresentation { target in
                if renameatx_np(AT_FDCWD, source, AT_FDCWD, target, UInt32(RENAME_EXCL)) == 0 { return }
                if errno == EEXIST, renameatx_np(AT_FDCWD, source, AT_FDCWD, target, UInt32(RENAME_SWAP)) == 0 { return }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
        }
    }
}

private extension ModelPack {
    func manifestDirectory(in root: URL) throws -> URL {
        let files = FileManager.default
        var pending = [root]
        var source: URL?
        while let directory = pending.popLast() {
            try Task.checkCancellation()
            for item in try files.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isDirectoryKey],
                                                      options: .skipsHiddenFiles) {
                if item.lastPathComponent == manifestFileName, item.isRegularModelFile {
                    guard source == nil else { throw ModelDownloadError.invalidArchive("Multiple copies of \(manifestFileName).") }
                    source = directory
                } else if item.isModelDirectory, item.lastPathComponent != "__MACOSX",
                          !["mlpackage", "mlmodelc"].contains(item.pathExtension) {
                    pending.append(item)
                }
            }
        }
        guard let source else { throw ModelDownloadError.missingManifest(manifestFileName) }
        return source
    }

    func stageNames(in directory: URL) throws -> [String] {
        let manifest = directory.appending(component: manifestFileName)
        guard manifest.isRegularModelFile else { throw ModelDownloadError.missingManifest(manifestFileName) }
        let data = try Data(contentsOf: manifest)
        let decoder = JSONDecoder()
        let names: [String]
        do {
            names = switch self {
            case .reconstruction: try decoder.decode([ModelStage].self, from: data).map(\.name)
            case .streaming: try decoder.decode(StreamingManifest.self, from: data).stages.map(\.name)
            }
        } catch {
            throw ModelDownloadError.invalidArchive("Could not decode \(manifestFileName).")
        }
        guard !names.isEmpty, Set(names).count == names.count, names.allSatisfy(ModelArchive.isSafePathComponent) else {
            throw ModelDownloadError.invalidArchive("Invalid stage names in \(manifestFileName).")
        }
        return names
    }
}

private extension URL {
    var isRegularModelFile: Bool {
        (try? resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
    }

    var isModelDirectory: Bool {
        (try? resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
    }

    var compiledModelName: String {
        deletingPathExtension().lastPathComponent + ".mlmodelc"
    }
}
