import Foundation
import zlib

/// Extracts single-disk ZIP model packs with stored or raw DEFLATE entries.
enum ModelArchive {
    static let chunkSize = 256 * 1024

    private struct Entry {
        let path: String
        let components: [String]
        let name: Data
        let isDirectory: Bool
        let method: UInt16
        let flags: UInt16
        let crc: UInt32
        let compressedSize: Int
        let size: Int
        let localOffset: Int
    }

    @concurrent
    static func extract(_ archive: URL, to destination: URL) async throws {
        let file = try FileHandle(forReadingFrom: archive)
        defer { try? file.close() }
        let (entries, directoryOffset) = try readDirectory(from: file)
        let files = FileManager.default
        // Every parent initially belongs to this extraction. ZIP entries cannot create links.
        try files.createDirectory(at: destination, withIntermediateDirectories: false)
        for (index, entry) in entries.enumerated() {
            try Task.checkCancellation()
            let limit = index + 1 < entries.count ? entries[index + 1].localOffset : directoryOffset
            try seekToPayload(of: entry, before: limit, in: file)
            let target = entry.components.reduce(destination) {
                $0.appending(component: $1, directoryHint: .notDirectory)
            }
            if entry.isDirectory {
                try files.createDirectory(at: target, withIntermediateDirectories: true)
                try extractPayload(of: entry, from: file, to: nil)
            } else {
                guard !files.fileExists(atPath: target.path(percentEncoded: false)) else {
                    throw ModelDownloadError.invalidArchive("Duplicate ZIP destination \(entry.path).")
                }
                try files.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
                let output = try createFile(at: target)
                defer { try? output.close() }
                try extractPayload(of: entry, from: file, to: output)
                try output.close()
            }
        }
    }

    static func isSafePathComponent(_ component: String) -> Bool {
        !component.isEmpty && component != "." && component != ".."
            && !component.utf8.contains { [0, 0x2F, 0x3A, 0x5C].contains($0) }
    }

    static func createFile(at url: URL) throws -> FileHandle {
        try Data().write(to: url, options: .withoutOverwriting)
        return try FileHandle(forWritingTo: url)
    }

    // ZIP stores entry sizes and offsets in the central directory, even when the local
    // headers defer them to a data descriptor after the payload.
    private static func readDirectory(from file: FileHandle) throws -> ([Entry], Int) {
        let fileSize = try file.seekToEnd()
        guard let size = Int(exactly: fileSize), size >= 22 else {
            throw ModelDownloadError.invalidArchive("Missing ZIP end record.")
        }
        let tailSize = min(size, 22 + Int(UInt16.max))
        let tailOffset = size - tailSize
        try file.seek(toOffset: UInt64(tailOffset))
        let tail = try read(tailSize, from: file)
        guard let end = (0...(tailSize - 22)).reversed().first(where: {
            tail.u32(at: $0) == 0x0605_4b50 && $0 + 22 + Int(tail.u16(at: $0 + 20)) == tailSize
        }) else {
            throw ModelDownloadError.invalidArchive("Missing ZIP end record.")
        }

        let count = Int(tail.u16(at: end + 10))
        let length = Int(tail.u32(at: end + 12))
        let offset = Int(tail.u32(at: end + 16))
        guard tail.u16(at: end + 4) == 0, tail.u16(at: end + 6) == 0,
              Int(tail.u16(at: end + 8)) == count, count < Int(UInt16.max),
              length < Int(UInt32.max), offset < Int(UInt32.max) else {
            throw ModelDownloadError.invalidArchive("Multi-disk ZIP and ZIP64 archives are unsupported.")
        }
        let directoryEnd = offset + length
        guard directoryEnd == tailOffset + end, count <= length / 46 else {
            throw ModelDownloadError.invalidArchive("Invalid ZIP central directory.")
        }

        try file.seek(toOffset: UInt64(offset))
        var cursor = offset
        var entries: [Entry] = []
        for _ in 0..<count {
            try Task.checkCancellation()
            guard directoryEnd - cursor >= 46 else {
                throw ModelDownloadError.invalidArchive("Truncated ZIP central directory.")
            }
            let header = try read(46, from: file)
            let nameLength = Int(header.u16(at: 28))
            let next = cursor + 46 + nameLength + Int(header.u16(at: 30)) + Int(header.u16(at: 32))
            guard header.u32(at: 0) == 0x0201_4b50, next <= directoryEnd, header.u16(at: 34) == 0 else {
                throw ModelDownloadError.invalidArchive("Invalid ZIP central directory entry.")
            }
            let name = try read(nameLength, from: file)
            entries.append(try readEntry(header: header, name: name))
            cursor = next
            try file.seek(toOffset: UInt64(cursor))
        }
        guard cursor == directoryEnd else {
            throw ModelDownloadError.invalidArchive("Unexpected data in the ZIP central directory.")
        }
        return (entries.sorted { $0.localOffset < $1.localOffset }, offset)
    }

    private static func readEntry(header: Data, name: Data) throws -> Entry {
        guard let path = String(data: name, encoding: .utf8) else {
            throw ModelDownloadError.invalidArchive("A ZIP entry name is not UTF-8.")
        }
        let isDirectory = name.last == 0x2F
        let normalized = isDirectory ? name.dropLast() : name[...]
        let components = normalized.split(separator: 0x2F, omittingEmptySubsequences: false)
            .map { String(decoding: $0, as: UTF8.self) }
        guard !components.isEmpty, components.allSatisfy(isSafePathComponent) else {
            throw ModelDownloadError.invalidArchive("Unsafe ZIP path \(path.debugDescription).")
        }

        // UNIX and macOS creators write the file type in the upper half of the attrs.
        let creator = header[5]
        if creator == 3 || creator == 19 {
            let type = (header.u32(at: 38) >> 16) & 0xF000
            guard type == 0 || type == (isDirectory ? 0x4000 : 0x8000) else {
                throw ModelDownloadError.invalidArchive("Unsupported ZIP file type for \(path).")
            }
        }
        let flags = header.u16(at: 8)
        let method = header.u16(at: 10)
        let compressedSize = Int(header.u32(at: 20))
        let size = Int(header.u32(at: 24))
        let localOffset = Int(header.u32(at: 42))
        // Permit DEFLATE options, a data descriptor, and the UTF-8 name flag.
        guard (flags & ~0x080E) == 0, method == 0 || method == 8,
              compressedSize < Int(UInt32.max), size < Int(UInt32.max), localOffset < Int(UInt32.max),
              method != 0 || compressedSize == size, !isDirectory || size == 0 else {
            throw ModelDownloadError.invalidArchive("Unsupported ZIP entry \(path).")
        }
        return Entry(path: path, components: components, name: name, isDirectory: isDirectory, method: method, flags: flags,
                     crc: header.u32(at: 16), compressedSize: compressedSize, size: size, localOffset: localOffset)
    }

    private static func seekToPayload(of entry: Entry, before limit: Int, in file: FileHandle) throws {
        guard entry.localOffset + 30 <= limit else {
            throw ModelDownloadError.invalidArchive("Invalid ZIP local offset for \(entry.path).")
        }
        try file.seek(toOffset: UInt64(entry.localOffset))
        let header = try read(30, from: file)
        let nameLength = Int(header.u16(at: 26))
        let start = entry.localOffset + 30 + nameLength + Int(header.u16(at: 28))
        guard header.u32(at: 0) == 0x0403_4b50,
              header.u16(at: 6) == entry.flags, header.u16(at: 8) == entry.method,
              start + entry.compressedSize <= limit, nameLength == entry.name.count,
              try read(nameLength, from: file) == entry.name else {
            throw ModelDownloadError.invalidArchive("Invalid ZIP local header for \(entry.path).")
        }
        try file.seek(toOffset: UInt64(start))
    }

    private static func extractPayload(of entry: Entry, from input: FileHandle, to output: FileHandle?) throws {
        var written = 0
        var crc: uLong = 0
        func write(_ data: Data) throws {
            guard data.count <= entry.size - written else {
                throw ModelDownloadError.invalidArchive("Incorrect ZIP entry size for \(entry.path).")
            }
            crc = data.withUnsafeBytes { crc32(crc, $0.bindMemory(to: Bytef.self).baseAddress, uInt($0.count)) }
            try output?.write(contentsOf: data)
            written += data.count
        }

        if entry.method == 0 {
            var remaining = entry.size
            while remaining > 0 {
                try Task.checkCancellation()
                let data = try read(min(remaining, chunkSize), from: input)
                try write(data)
                remaining -= data.count
            }
        } else {
            try inflate(entry, from: input, write: write)
        }

        guard written == entry.size, crc == entry.crc else {
            throw ModelDownloadError.invalidArchive("Size or CRC-32 mismatch for ZIP entry \(entry.path).")
        }
    }

    private static func inflate(_ entry: Entry, from input: FileHandle, write: (Data) throws -> Void) throws {
        var stream = z_stream()
        guard inflateInit2_(&stream, -MAX_WBITS, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size)) == Z_OK else {
            throw ModelDownloadError.invalidArchive("Could not initialize ZIP decompression.")
        }
        defer { inflateEnd(&stream) }
        var remaining = entry.compressedSize
        var buffer = Data(count: chunkSize)
        while remaining > 0 {
            let data = try read(min(remaining, chunkSize), from: input)
            remaining -= data.count
            let ended = try data.withUnsafeBytes { bytes in
                stream.next_in = UnsafeMutablePointer(mutating: bytes.bindMemory(to: Bytef.self).baseAddress)
                stream.avail_in = uInt(bytes.count)
                defer { stream.next_in = nil }
                repeat {
                    try Task.checkCancellation()
                    let status = buffer.withUnsafeMutableBytes { output in
                        stream.next_out = output.bindMemory(to: Bytef.self).baseAddress
                        stream.avail_out = uInt(output.count)
                        defer { stream.next_out = nil }
                        return zlib.inflate(&stream, Z_NO_FLUSH)
                    }
                    if status == Z_BUF_ERROR, stream.avail_in == 0 { break }
                    guard status == Z_OK || status == Z_STREAM_END else {
                        throw ModelDownloadError.invalidArchive("Invalid DEFLATE stream for \(entry.path).")
                    }

                    let produced = chunkSize - Int(stream.avail_out)
                    if produced > 0 { try write(buffer.prefix(produced)) }
                    if status == Z_STREAM_END {
                        guard stream.avail_in == 0, remaining == 0 else {
                            throw ModelDownloadError.invalidArchive("Trailing DEFLATE data for \(entry.path).")
                        }
                        return true
                    }
                } while stream.avail_in > 0 || stream.avail_out == 0
                return false
            }
            if ended { return }
        }
        throw ModelDownloadError.invalidArchive("Truncated DEFLATE stream for \(entry.path).")
    }

    private static func read(_ count: Int, from file: FileHandle) throws -> Data {
        guard count > 0 else { return Data() }
        guard let data = try file.read(upToCount: count), data.count == count else {
            throw ModelDownloadError.invalidArchive("Unexpected end of ZIP data.")
        }
        return data
    }
}

private extension Data {
    func u16(at offset: Int) -> UInt16 {
        withUnsafeBytes { UInt16(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: UInt16.self)) }
    }

    func u32(at offset: Int) -> UInt32 {
        withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) }
    }
}
