import CryptoKit
import Foundation
import Testing
import zlib
@testable import LingBotMapInference

@Suite struct ModelDownloaderTests {
    @Test func verifiesStreamingSHA256() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        let bytes = Data((0..<256).map(UInt8.init))
        var payload = Data()
        for _ in 0..<3000 { payload.append(bytes) }
        try payload.write(to: archive)

        let hash = "ac454a8c77462fc1e25633be4df674cc16d3ebb3c1361d2967767f6c600a1f2f"
        try await ModelDownloader.verifySHA256(of: archive, expected: hash)
        try await ModelDownloader.verifySHA256(of: archive, expected: "\(hash.uppercased())  models.zip\n")
        let incorrect = String(repeating: "0", count: 64)
        await #expect(throws: ModelDownloadError.checksumMismatch(expected: incorrect, actual: hash)) {
            try await ModelDownloader.verifySHA256(of: archive, expected: incorrect)
        }
    }

    @Test func extractsStoredAndDeflatedEntries() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        let target = root.appending(component: "extracted")
        let stored = Data(repeating: 0xC1, count: ModelArchive.chunkSize * 2 + 1)
        let deflated = Data(repeating: 0xD2, count: ModelArchive.chunkSize * 3)
        try zip([
            ZIPFile("models/"),
            ZIPFile("models/weights.bin", stored),
            ZIPFile("models/nested/compressed.bin", deflated, method: 8, descriptor: true),
            ZIPFile("models/nested/empty.bin", method: 8),
        ]).write(to: archive)

        try await ModelArchive.extract(archive, to: target)

        #expect(try Data(contentsOf: target.appending(path: "models/weights.bin")) == stored)
        #expect(try Data(contentsOf: target.appending(path: "models/nested/compressed.bin")) == deflated)
        #expect(try Data(contentsOf: target.appending(path: "models/nested/empty.bin")).isEmpty)
    }

    @Test(arguments: ["../outside", "models/../../outside", "/outside", "models/..\\outside", "C:/outside"])
    func rejectsZIPSlip(path: String) async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        let target = root.appending(component: "extracted")
        try zip([ZIPFile(path, Data([1]))]).write(to: archive)

        await #expect(throws: ModelDownloadError.self) {
            try await ModelArchive.extract(archive, to: target)
        }
        #expect(!FileManager.default.fileExists(atPath: target.path(percentEncoded: false)))
        #expect(!FileManager.default.fileExists(atPath: root.appending(component: "outside").path(percentEncoded: false)))
    }

    @Test func rejectsSymbolicLinksAndCorruptPayloads() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        let symlink = ZIPFile("link", Data("../outside".utf8), unixMode: 0xA1FF)
        try zip([symlink]).write(to: archive)
        await #expect(throws: ModelDownloadError.self) {
            try await ModelArchive.extract(archive, to: root.appending(component: "symlink"))
        }

        var corrupt = try zip([ZIPFile("file", Data([1]))])
        corrupt[34] = 2 // First byte of the stored payload after the 30-byte header and name.
        try corrupt.write(to: archive)
        await #expect(throws: ModelDownloadError.invalidArchive("Size or CRC-32 mismatch for ZIP entry file.")) {
            try await ModelArchive.extract(archive, to: root.appending(component: "corrupt"))
        }
    }

    @Test(arguments: ModelPack.allCases)
    func preparesAndRepairsCachedPack(pack: ModelPack) async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = root.appending(component: "cache")
        let archive = root.appending(component: "models.zip")
        let contents = try modelPackZIP(pack)
        try contents.write(to: archive)
        let hash = SHA256.hash(data: contents).map { String(format: "%02x", $0) }.joined()
        let downloader = ModelDownloader(cacheDirectory: cache)
        let progress = ProgressLog()
        #expect(await downloader.cachedLocation(for: pack) == nil)

        let location = try await downloader.prepare(pack, archiveURL: archive, expectedSHA256: hash) {
            await progress.append($0)
        }

        let directory = try #require(location.directory)
        #expect(directory.standardizedFileURL == cache.appending(component: pack.rawValue, directoryHint: .isDirectory).standardizedFileURL)
        let manifest = directory.appending(component: pack.manifestFileName)
        #expect(FileManager.default.fileExists(atPath: manifest.path(percentEncoded: false)))
        let compiled = directory.appending(path: "TestStage.mlmodelc/weights/weight.bin")
        #expect(try Data(contentsOf: compiled) == Data([1, 2, 3]))
        #expect(try directory.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)

        let updates = await progress.values
        #expect(updates.map(\.phase) == [.downloading, .downloading, .verifying, .extracting,
                                        .compiling(completed: 0, total: 1), .compiling(completed: 1, total: 1), .ready])
        #expect(updates.map(\.fractionCompleted) == updates.map(\.fractionCompleted).sorted())
        #expect(updates.last?.fractionCompleted == 1)
        #expect(updates.last?.bytesReceived == Int64(contents.count))
        #expect(updates.last?.totalBytes == Int64(contents.count))
        #expect(await downloader.cachedLocation(for: pack)?.directory == directory)

        let fastPath = ProgressLog()
        let cached = try await downloader.prepare(pack, archiveURL: root.appending(component: "missing.zip")) {
            await fastPath.append($0)
        }
        #expect(cached.directory == directory)
        #expect(await fastPath.values.map(\.phase) == [.ready])

        try FileManager.default.removeItem(at: directory.appending(component: "TestStage.mlmodelc"))
        #expect(await downloader.cachedLocation(for: pack) == nil)
        #expect(try await downloader.prepare(pack, archiveURL: archive).directory == directory)
        #expect(try Data(contentsOf: compiled) == Data([1, 2, 3]))

        try await downloader.clearCache(for: pack)
        #expect(await downloader.cachedLocation(for: pack) == nil)
        #expect(!FileManager.default.fileExists(atPath: directory.path(percentEncoded: false)))
    }

    @Test func clearingDuringPreparationPreventsPublishing() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        try modelPackZIP(.reconstruction).write(to: archive)
        let downloader = ModelDownloader(cacheDirectory: root.appending(component: "cache"))

        await #expect(throws: ModelDownloadError.cancelled) {
            try await downloader.prepare(archiveURL: archive) { update in
                if update.phase == .compiling(completed: 1, total: 1) {
                    await #expect(throws: Never.self) { try await downloader.clearCache() }
                }
            }
        }
        #expect(await downloader.cachedLocation(for: .reconstruction) == nil)
        #expect(try await downloader.prepare(archiveURL: archive).directory != nil)
    }

    @Test func cancelledTaskCanRetry() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        try modelPackZIP(.reconstruction).write(to: archive)
        let downloader = ModelDownloader(cacheDirectory: root.appending(component: "cache"))

        await #expect(throws: ModelDownloadError.cancelled) {
            try await Task {
                try await downloader.prepare(archiveURL: archive) { update in
                    if update.phase == .extracting {
                        withUnsafeCurrentTask { $0?.cancel() }
                    }
                }
            }.value
        }
        #expect(await downloader.cachedLocation(for: .reconstruction) == nil)
        #expect(try await downloader.prepare(archiveURL: archive).directory != nil)
    }

    @Test func concurrentPreparationsCoalesce() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let archive = root.appending(component: "models.zip")
        try modelPackZIP(.reconstruction).write(to: archive)
        let downloader = ModelDownloader(cacheDirectory: root.appending(component: "cache"))

        let firstLog = ProgressLog()
        let secondLog = ProgressLog()
        async let first = downloader.prepare(.reconstruction, archiveURL: archive) { update in
            await firstLog.append(update)
        }
        async let second = downloader.prepare(.reconstruction, archiveURL: archive) { update in
            await secondLog.append(update)
        }
        let (locA, locB) = try await (first, second)
        #expect(locA.directory != nil && locA.directory == locB.directory)
        let phasesA = await firstLog.values.map(\.phase)
        let phasesB = await secondLog.values.map(\.phase)
        // Exactly one caller did the work; the other saw `.ready` from the cache.
        #expect((phasesA == [.ready]) != (phasesB == [.ready]))
    }

    @Test func preparesPackWithCompanionStreamingManifest() async throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = root.appending(component: "cache")
        let archive = root.appending(component: "LingBotMapV1.zip")
        let stages = #"[{"name":"TestStage","inputs":[],"outputs":[]}]"#
        let streaming = #"{"side":224,"maxFrames":12,"maxPositions":256,"tokensPerFrame":262,"functionName":"stream","stages":\#(stages)}"#
        try zip([
            ZIPFile("Models/ReconstructionStages.json", Data(stages.utf8)),
            ZIPFile("Models/StreamingStages.json", Data(streaming.utf8)),
            ZIPFile("Models/TestStage.mlmodelc/weights/weight.bin", Data([4, 5, 6]), method: 8),
        ]).write(to: archive)

        let downloader = ModelDownloader(cacheDirectory: cache)
        let location = try await downloader.prepare(.reconstruction, archiveURL: archive)
        #expect(ReconstructionEngine.isAvailable(at: location))
        #expect(StreamingReconstructionEngine.isAvailable(at: location))
    }

    private actor ProgressLog {
        private(set) var values: [ModelDownloadProgress] = []

        func append(_ value: ModelDownloadProgress) { values.append(value) }
    }

    private func temporaryDirectory() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        return root
    }

    private func modelPackZIP(_ pack: ModelPack) throws -> Data {
        let stages = #"[{"name":"TestStage","inputs":[],"outputs":[]}]"#
        let manifest = switch pack {
        case .reconstruction: stages
        case .streaming: #"{"side":224,"maxFrames":2,"tokensPerFrame":1,"stages":\#(stages)}"#
        }
        return try zip([
            ZIPFile("Models/\(pack.manifestFileName)", Data(manifest.utf8)),
            ZIPFile("Models/TestStage.mlmodelc/weights/weight.bin", Data([1, 2, 3]), method: 8),
        ])
    }

    private struct ZIPFile {
        let path: String
        let data: Data
        let method: UInt16
        let descriptor: Bool
        let unixMode: UInt16

        init(_ path: String, _ data: Data = Data(), method: UInt16 = 0, descriptor: Bool = false,
             unixMode: UInt16 = 0) {
            self.path = path
            self.data = data
            self.method = method
            self.descriptor = descriptor
            self.unixMode = unixMode
        }
    }

    private func zip(_ entries: [ZIPFile]) throws -> Data {
        var local = Data()
        var central = Data()
        for entry in entries {
            let offset = UInt32(local.count)
            let name = Data(entry.path.utf8)
            let compressed = entry.method == 8 ? try deflate(entry.data) : entry.data
            let crc = entry.data.withUnsafeBytes {
                UInt32(crc32(0, $0.bindMemory(to: Bytef.self).baseAddress, uInt($0.count)))
            }
            let flags: UInt16 = entry.descriptor ? 8 : 0
            let attributes = UInt32(entry.unixMode) << 16

            local.appendZIP(UInt32(0x0403_4B50), UInt16(20), flags, entry.method, UInt32(0))
            if entry.descriptor {
                local.appendZIP(UInt32(0), UInt32(0), UInt32(0))
            } else {
                local.appendZIP(crc, UInt32(compressed.count), UInt32(entry.data.count))
            }
            local.appendZIP(UInt16(name.count), UInt16(0))
            local.append(name)
            local.append(compressed)
            if entry.descriptor {
                local.appendZIP(UInt32(0x0807_4B50), crc, UInt32(compressed.count), UInt32(entry.data.count))
            }

            central.appendZIP(UInt32(0x0201_4B50), UInt16(0x0314), UInt16(20), flags, entry.method, UInt32(0))
            central.appendZIP(crc, UInt32(compressed.count), UInt32(entry.data.count), UInt16(name.count))
            central.appendZIP(UInt16(0), UInt16(0), UInt16(0), UInt16(0), attributes, offset)
            central.append(name)
        }
        let directoryOffset = UInt32(local.count)
        local.append(central)
        let count = UInt16(entries.count)
        local.appendZIP(UInt32(0x0605_4B50), UInt16(0), UInt16(0), count, count,
                        UInt32(central.count), directoryOffset, UInt16(0))
        return local
    }

    private func deflate(_ data: Data) throws -> Data {
        var stream = z_stream()
        let status = deflateInit2_(&stream, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8,
                                   Z_DEFAULT_STRATEGY, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size))
        try #require(status == Z_OK)
        defer { deflateEnd(&stream) }
        var result = Data(count: Int(deflateBound(&stream, uLong(data.count))))
        let end = data.withUnsafeBytes { input in
            result.withUnsafeMutableBytes { output in
                stream.next_in = UnsafeMutablePointer(mutating: input.bindMemory(to: Bytef.self).baseAddress)
                stream.avail_in = uInt(input.count)
                stream.next_out = output.bindMemory(to: Bytef.self).baseAddress
                stream.avail_out = uInt(output.count)
                return zlib.deflate(&stream, Z_FINISH)
            }
        }
        try #require(end == Z_STREAM_END)
        return result.prefix(Int(stream.total_out))
    }
}

private extension Data {
    mutating func appendZIP<each Value: FixedWidthInteger>(_ values: repeat each Value) {
        repeat appendLittleEndian(each values)
    }

    private mutating func appendLittleEndian<Value: FixedWidthInteger>(_ value: Value) {
        Swift.withUnsafeBytes(of: value.littleEndian) { append(contentsOf: $0) }
    }
}

private extension ModelLocation {
    var directory: URL? {
        guard case .directory(let url) = self else { return nil }
        return url
    }
}
