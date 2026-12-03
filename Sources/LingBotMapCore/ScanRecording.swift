import Foundation
import simd

/// The model inputs of a scan, saved so it can be replayed and compared offline.
///
/// The file holds a magic line, a JSON header, and the raw RGBA pixels of every
/// view at the preview and detail sizes.
public struct ScanRecording: Sendable {
    public var preview: [ScanFrame]
    public var detail: [ScanFrame]

    private static let magic = Data("LINGBOT-SCAN 1\n".utf8)

    private struct Header: Codable {
        struct View: Codable {
            let id: Int
            let transform: [Float]
            let intrinsics: [Float]
            let previewSide: Int
            let detailSide: Int
            let detailIntrinsics: [Float]
        }
        let views: [View]
    }

    public init(preview: [ScanFrame], detail: [ScanFrame]) {
        self.preview = preview
        self.detail = detail
    }

    public func data() throws -> Data {
        guard preview.count == detail.count, zip(preview, detail).allSatisfy({ $0.id == $1.id }) else {
            throw ReconstructionError.invalidFrame
        }
        let header = Header(views: zip(preview, detail).map { preview, detail in
            Header.View(
                id: preview.id, transform: Self.values(preview.transform), intrinsics: Self.values(preview.intrinsics),
                previewSide: preview.side, detailSide: detail.side, detailIntrinsics: Self.values(detail.intrinsics)
            )
        })
        let json = try JSONEncoder().encode(header)
        let pixelBytes = preview.reduce(0) { $0 + $1.rgb.count } + detail.reduce(0) { $0 + $1.rgb.count }
        var data = Data()
        data.reserveCapacity(Self.magic.count + 4 + json.count + pixelBytes)
        data.append(Self.magic)
        withUnsafeBytes(of: UInt32(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        for (preview, detail) in zip(preview, detail) {
            data.append(contentsOf: preview.rgb)
            data.append(contentsOf: detail.rgb)
        }
        return data
    }

    public init(data: Data) throws {
        guard data.starts(with: Self.magic), data.count >= Self.magic.count + 4 else { throw ReconstructionError.invalidFrame }
        var offset = data.startIndex + Self.magic.count
        let length = Int(UInt32(littleEndian: data[offset..<(offset + 4)].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }))
        offset += 4
        guard offset + length <= data.endIndex else { throw ReconstructionError.invalidFrame }
        let header = try JSONDecoder().decode(Header.self, from: data[offset..<(offset + length)])
        offset += length
        func pixels(_ side: Int) throws -> [UInt8] {
            guard side > 0, side <= 8_192 else { throw ReconstructionError.invalidFrame }
            let count = side * side * 4
            guard offset + count <= data.endIndex else { throw ReconstructionError.invalidFrame }
            defer { offset += count }
            return [UInt8](data[offset..<(offset + count)])
        }
        var preview: [ScanFrame] = []
        var detail: [ScanFrame] = []
        for view in header.views {
            guard view.transform.count == 16, view.intrinsics.count == 4, view.detailIntrinsics.count == 4 else {
                throw ReconstructionError.invalidFrame
            }
            let transform = simd_float4x4(columns: (
                SIMD4(view.transform[0..<4]), SIMD4(view.transform[4..<8]),
                SIMD4(view.transform[8..<12]), SIMD4(view.transform[12..<16])
            ))
            preview.append(ScanFrame(id: view.id, rgb: try pixels(view.previewSide), side: view.previewSide,
                                     transform: transform, intrinsics: SIMD4(view.intrinsics)))
            detail.append(ScanFrame(id: view.id, rgb: try pixels(view.detailSide), side: view.detailSide,
                                    transform: transform, intrinsics: SIMD4(view.detailIntrinsics)))
        }
        self.init(preview: preview, detail: detail)
    }

    private static func values(_ matrix: simd_float4x4) -> [Float] {
        [matrix.columns.0, matrix.columns.1, matrix.columns.2, matrix.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
    }

    private static func values(_ vector: SIMD4<Float>) -> [Float] { [vector.x, vector.y, vector.z, vector.w] }
}
