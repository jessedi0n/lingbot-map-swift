import Foundation

/// Per-view metric depth maps saved alongside a `ScanRecording` for offline ground-truth evaluation.
///
/// The file format matches `scripts/arkitscenes_to_lingbotscan.py` and `lingbot-replay`:
/// `"LINGBOT-DEPTH 1\n"`, little-endian `UInt32` `side`, little-endian `UInt32` `count`,
/// followed by `count * side * side` little-endian `Float32` depths in meters (`0` = invalid).
public struct GroundTruthDepth: Sendable, Equatable {
    public static let defaultSide = 192
    private static let magic = Data("LINGBOT-DEPTH 1\n".utf8)

    public let side: Int
    public var depths: [[Float]]

    public init(side: Int = defaultSide, depths: [[Float]] = []) {
        self.side = side
        self.depths = depths
    }

    /// True if at least one view contains a positive finite depth sample.
    public var hasValidDepth: Bool {
        depths.contains { view in view.contains { $0.isFinite && $0 > 0 } }
    }

    public func data() throws -> Data {
        guard side > 0, side <= 8_192 else { throw ReconstructionError.invalidFrame }
        let pixels = side * side
        guard depths.allSatisfy({ $0.count == pixels }) else { throw ReconstructionError.invalidFrame }
        var data = Data()
        data.reserveCapacity(Self.magic.count + 8 + depths.count * pixels * 4)
        data.append(Self.magic)
        withUnsafeBytes(of: UInt32(side).littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt32(depths.count).littleEndian) { data.append(contentsOf: $0) }
        for view in depths {
            for value in view {
                let sanitized: Float = value.isFinite && value > 0 ? value : 0
                withUnsafeBytes(of: sanitized.bitPattern.littleEndian) { data.append(contentsOf: $0) }
            }
        }
        return data
    }

    public init(data: Data) throws {
        guard data.starts(with: Self.magic), data.count >= Self.magic.count + 8 else {
            throw ReconstructionError.invalidFrame
        }
        var offset = data.startIndex + Self.magic.count
        func readUInt32() -> Int {
            defer { offset += 4 }
            return Int(UInt32(littleEndian: data[offset..<(offset + 4)].withUnsafeBytes {
                $0.loadUnaligned(as: UInt32.self)
            }))
        }
        let side = readUInt32()
        let count = readUInt32()
        guard side > 0, side <= 8_192, count >= 0 else { throw ReconstructionError.invalidFrame }
        let (pixels, overflow1) = side.multipliedReportingOverflow(by: side)
        let (totalFloats, overflow2) = count.multipliedReportingOverflow(by: pixels)
        let (payloadBytes, overflow3) = totalFloats.multipliedReportingOverflow(by: 4)
        guard !overflow1, !overflow2, !overflow3, data.endIndex - offset == payloadBytes else {
            throw ReconstructionError.invalidFrame
        }
        let depths = (0..<count).map { view in
            let start = offset + view * pixels * 4
            return data[start..<(start + pixels * 4)].withUnsafeBytes { bytes in
                (0..<pixels).map {
                    Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
                }
            }
        }
        self.init(side: side, depths: depths)
    }
}
