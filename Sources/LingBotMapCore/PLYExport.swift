import Foundation

@inline(__always)
private func writeLittleEndian(_ value: UInt32, to bytes: UnsafeMutableRawBufferPointer, at offset: inout Int) {
    bytes[offset] = UInt8(truncatingIfNeeded: value)
    bytes[offset + 1] = UInt8(truncatingIfNeeded: value >> 8)
    bytes[offset + 2] = UInt8(truncatingIfNeeded: value >> 16)
    bytes[offset + 3] = UInt8(truncatingIfNeeded: value >> 24)
    offset += 4
}

@inline(__always)
private func readLittleEndianUInt32(from bytes: UnsafeRawBufferPointer, at offset: inout Int) -> UInt32 {
    let value = UInt32(bytes[offset])
        | (UInt32(bytes[offset + 1]) << 8)
        | (UInt32(bytes[offset + 2]) << 16)
        | (UInt32(bytes[offset + 3]) << 24)
    offset += 4
    return value
}

@inline(__always)
private func readLittleEndianFloat(from bytes: UnsafeRawBufferPointer, at offset: inout Int) -> Float {
    Float(bitPattern: readLittleEndianUInt32(from: bytes, at: &offset))
}

private struct PLYHeader {
    let vertexCount: Int
    let faceCount: Int
    let vertexProperties: [String]
    let bodyOffset: Int

    init(data: Data) throws {
        let marker = Data("end_header\n".utf8)
        guard let range = data.range(of: marker) else {
            throw ReconstructionError.invalidGeometry
        }
        guard let text = String(data: data[..<range.lowerBound], encoding: .utf8) else {
            throw ReconstructionError.invalidGeometry
        }
        var isBinaryLE = false
        var vertexCount = 0
        var faceCount = 0
        var currentElement = ""
        var vertexProperties: [String] = []
        for rawLine in text.split(separator: "\n", omittingEmptySubsequences: true) {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line == "format binary_little_endian 1.0" {
                isBinaryLE = true
            } else if line.hasPrefix("element vertex ") {
                currentElement = "vertex"
                guard let n = Int(line.dropFirst("element vertex ".count)), n >= 0 else {
                    throw ReconstructionError.invalidGeometry
                }
                vertexCount = n
            } else if line.hasPrefix("element face ") {
                currentElement = "face"
                guard let n = Int(line.dropFirst("element face ".count)), n >= 0 else {
                    throw ReconstructionError.invalidGeometry
                }
                faceCount = n
            } else if line.hasPrefix("element ") {
                currentElement = "other"
            } else if line.hasPrefix("property "), currentElement == "vertex" {
                vertexProperties.append(String(line.dropFirst("property ".count)))
            }
        }
        guard isBinaryLE else { throw ReconstructionError.invalidGeometry }
        self.vertexCount = vertexCount
        self.faceCount = faceCount
        self.vertexProperties = vertexProperties
        self.bodyOffset = range.upperBound
    }
}

extension PointCloud {
    /// Reads a binary little-endian point cloud PLY written by `plyData()`, turning Y-up coordinates
    /// back into the library's Y-down, Z-forward scene frame.
    public init(plyData data: Data) throws {
        let header = try PLYHeader(data: data)
        let expected = ["float x", "float y", "float z", "uchar red", "uchar green", "uchar blue"]
        guard header.vertexProperties == expected else {
            throw ReconstructionError.invalidGeometry
        }
        let payloadBytes = header.vertexCount * 15
        guard data.count >= header.bodyOffset + payloadBytes else {
            throw ReconstructionError.invalidGeometry
        }
        var points: [ColoredPoint] = []
        points.reserveCapacity(header.vertexCount)
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            var offset = header.bodyOffset
            for index in 0..<header.vertexCount {
                if index.isMultiple(of: 8192) { try Task.checkCancellation() }
                let x = readLittleEndianFloat(from: raw, at: &offset)
                let y = readLittleEndianFloat(from: raw, at: &offset)
                let z = readLittleEndianFloat(from: raw, at: &offset)
                let r = raw[offset]
                let g = raw[offset + 1]
                let b = raw[offset + 2]
                offset += 3
                points.append(ColoredPoint(position: SIMD3(x, -y, -z), rgb: SIMD3(r, g, b)))
            }
        }
        try self.init(points: points)
    }

    /// A binary little-endian PLY file with Y up, as most 3D tools expect.
    public func plyData() throws -> Data {
        let header = """
            ply
            format binary_little_endian 1.0
            element vertex \(points.count)
            property float x
            property float y
            property float z
            property uchar red
            property uchar green
            property uchar blue
            end_header

            """
        let headerBytes = Array(header.utf8)
        var data = Data(count: headerBytes.count + points.count * 15)
        try data.withUnsafeMutableBytes { raw in
            raw.copyBytes(from: headerBytes)
            var offset = headerBytes.count
            for (index, point) in points.enumerated() {
                if index.isMultiple(of: 4096) { try Task.checkCancellation() }
                // The scene uses Y down and Z forward. Turning it about X keeps it right-handed.
                writeLittleEndian(point.position.x.bitPattern, to: raw, at: &offset)
                writeLittleEndian((-point.position.y).bitPattern, to: raw, at: &offset)
                writeLittleEndian((-point.position.z).bitPattern, to: raw, at: &offset)
                raw[offset] = point.rgb.x
                raw[offset + 1] = point.rgb.y
                raw[offset + 2] = point.rgb.z
                offset += 3
            }
        }
        return data
    }
}

extension Mesh {
    /// Reads a binary little-endian vertex-colored triangle mesh PLY written by `plyData()`,
    /// turning Y-up positions and normals back into the library's Y-down, Z-forward scene frame.
    public init(plyData data: Data) throws {
        let header = try PLYHeader(data: data)
        let expected = [
            "float x", "float y", "float z",
            "float nx", "float ny", "float nz",
            "uchar red", "uchar green", "uchar blue",
        ]
        guard header.vertexProperties == expected else {
            throw ReconstructionError.invalidGeometry
        }
        let payloadBytes = header.vertexCount * 27 + header.faceCount * 13
        guard data.count >= header.bodyOffset + payloadBytes else {
            throw ReconstructionError.invalidGeometry
        }
        var positions: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD3<UInt8>] = []
        var indices: [UInt32] = []
        positions.reserveCapacity(header.vertexCount)
        normals.reserveCapacity(header.vertexCount)
        colors.reserveCapacity(header.vertexCount)
        indices.reserveCapacity(header.faceCount * 3)
        let vertexLimit = UInt32(header.vertexCount)
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            var offset = header.bodyOffset
            for index in 0..<header.vertexCount {
                if index.isMultiple(of: 8192) { try Task.checkCancellation() }
                let x = readLittleEndianFloat(from: raw, at: &offset)
                let y = readLittleEndianFloat(from: raw, at: &offset)
                let z = readLittleEndianFloat(from: raw, at: &offset)
                let nx = readLittleEndianFloat(from: raw, at: &offset)
                let ny = readLittleEndianFloat(from: raw, at: &offset)
                let nz = readLittleEndianFloat(from: raw, at: &offset)
                let r = raw[offset]
                let g = raw[offset + 1]
                let b = raw[offset + 2]
                offset += 3
                positions.append(SIMD3(x, -y, -z))
                normals.append(SIMD3(nx, -ny, -nz))
                colors.append(SIMD3(r, g, b))
            }
            for face in 0..<header.faceCount {
                if face.isMultiple(of: 8192) { try Task.checkCancellation() }
                guard raw[offset] == 3 else { throw ReconstructionError.invalidGeometry }
                offset += 1
                let i0 = readLittleEndianUInt32(from: raw, at: &offset)
                let i1 = readLittleEndianUInt32(from: raw, at: &offset)
                let i2 = readLittleEndianUInt32(from: raw, at: &offset)
                guard i0 < vertexLimit, i1 < vertexLimit, i2 < vertexLimit else {
                    throw ReconstructionError.invalidGeometry
                }
                indices.append(i0)
                indices.append(i1)
                indices.append(i2)
            }
        }
        self.init()
        self.positions = positions
        self.normals = normals
        self.colors = colors
        self.indices = indices
    }

    /// A binary little-endian PLY file with vertex colors and triangles, Y up.
    public func plyData() throws -> Data {
        guard positions.count == normals.count, positions.count == colors.count else {
            throw ReconstructionError.invalidGeometry
        }
        let header = """
            ply
            format binary_little_endian 1.0
            element vertex \(positions.count)
            property float x
            property float y
            property float z
            property float nx
            property float ny
            property float nz
            property uchar red
            property uchar green
            property uchar blue
            element face \(triangleCount)
            property list uchar uint vertex_indices
            end_header

            """
        let headerBytes = Array(header.utf8)
        var data = Data(count: headerBytes.count + positions.count * 27 + triangleCount * 13)
        try data.withUnsafeMutableBytes { raw in
            raw.copyBytes(from: headerBytes)
            var offset = headerBytes.count
            for index in positions.indices {
                if index.isMultiple(of: 4096) { try Task.checkCancellation() }
                let position = positions[index], normal = normals[index], color = colors[index]
                // Turn the Y-down, Z-forward scene about X, as for point clouds.
                writeLittleEndian(position.x.bitPattern, to: raw, at: &offset)
                writeLittleEndian((-position.y).bitPattern, to: raw, at: &offset)
                writeLittleEndian((-position.z).bitPattern, to: raw, at: &offset)
                writeLittleEndian(normal.x.bitPattern, to: raw, at: &offset)
                writeLittleEndian((-normal.y).bitPattern, to: raw, at: &offset)
                writeLittleEndian((-normal.z).bitPattern, to: raw, at: &offset)
                raw[offset] = color.x
                raw[offset + 1] = color.y
                raw[offset + 2] = color.z
                offset += 3
            }
            let faceLimit = triangleCount * 3
            for triangle in stride(from: 0, to: faceLimit, by: 3) {
                if triangle.isMultiple(of: 12_288) { try Task.checkCancellation() }
                raw[offset] = 3
                offset += 1
                writeLittleEndian(indices[triangle], to: raw, at: &offset)
                writeLittleEndian(indices[triangle + 1], to: raw, at: &offset)
                writeLittleEndian(indices[triangle + 2], to: raw, at: &offset)
            }
        }
        return data
    }
}
