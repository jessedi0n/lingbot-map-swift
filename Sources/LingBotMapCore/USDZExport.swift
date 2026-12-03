import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import simd
import zlib

extension TexturedMesh {
    /// Writes `<name>.obj`, `<name>.mtl`, `<name>.png`, and optionally `<name>_normal.png` next to `objURL`.
    public func writeOBJ(to objURL: URL) throws {
        let baseURL = objURL.deletingPathExtension()
        let baseName = baseURL.lastPathComponent
        let mtlURL = baseURL.appendingPathExtension("mtl")
        let pngURL = baseURL.appendingPathExtension("png")

        try pngData(rgba: textureRGBA, sRGB: true).write(to: pngURL, options: .atomic)
        var bumpLine = ""
        if let normalRGBA {
            let normalName = "\(baseName)_normal.png"
            let normalURL = baseURL.deletingLastPathComponent().appending(path: normalName)
            try pngData(rgba: normalRGBA, sRGB: false).write(to: normalURL, options: .atomic)
            bumpLine = "\nmap_Bump \(normalName)\nnorm \(normalName)"
        }

        let mtl = """
            newmtl scan_material
            Ka 0.000 0.000 0.000
            Kd 1.000 1.000 1.000
            Ks 0.000 0.000 0.000
            d 1.0
            illum 1
            map_Kd \(baseName).png\(bumpLine)
            """
        try Data(mtl.utf8).write(to: mtlURL, options: .atomic)

        var obj = String()
        obj.reserveCapacity(mesh.positions.count * 48 + uvs.count * 24 + mesh.triangleCount * 36)
        obj += "mtllib \(baseName).mtl\n"
        obj += "usemtl scan_material\n"
        // Turn Y-down, Z-forward scene coordinates about X to match standard Y-up OBJ/PLY.
        for p in mesh.positions {
            obj += String(format: "v %.5f %.5f %.5f\n", p.x, -p.y, -p.z)
        }
        for n in mesh.normals {
            obj += String(format: "vn %.5f %.5f %.5f\n", n.x, -n.y, -n.z)
        }
        for uv in uvs {
            obj += String(format: "vt %.5f %.5f\n", uv.x, uv.y)
        }
        let triCount = mesh.triangleCount
        for t in 0..<triCount {
            let c0 = t * 3
            let v0 = Int(mesh.indices[c0]) + 1
            let v1 = Int(mesh.indices[c0 + 1]) + 1
            let v2 = Int(mesh.indices[c0 + 2]) + 1
            let vt0 = c0 + 1, vt1 = c0 + 2, vt2 = c0 + 3
            obj += "f \(v0)/\(vt0)/\(v0) \(v1)/\(vt1)/\(v1) \(v2)/\(vt2)/\(v2)\n"
        }
        try Data(obj.utf8).write(to: objURL, options: .atomic)
    }

    /// Exports a self-contained `.usdz` archive with an explicit `UsdPreviewSurface` + `UsdUVTexture`
    /// material, embedded sRGB PNG color atlas, and optional tangent-space normal map for AR Quick Look,
    /// RealityKit, and 3D tools.
    ///
    /// - Parameter recenterToFloor: When `true` (the default), translates the scan so the detected floor
    ///   sits at `Y = 0` and the X/Z bounds are centered on the origin, so it rests on the ground in
    ///   Quick Look and AR instead of floating around the first camera position.
    public func writeUSDZ(to usdzURL: URL, recenterToFloor: Bool = true) throws {
        guard !mesh.positions.isEmpty, mesh.triangleCount > 0, uvs.count == mesh.indices.count else {
            throw ReconstructionError.invalidGeometry
        }
        let colorPNG = try pngData(rgba: textureRGBA, sRGB: true)
        let normalPNG = try normalRGBA.map { try pngData(rgba: $0, sRGB: false) }
        let usdaData = Data(makeUSDA(recenterToFloor: recenterToFloor).utf8)
        var entries: [(name: String, data: Data)] = [
            (name: "scan.usda", data: usdaData),
            (name: "scan.png", data: colorPNG),
        ]
        if let normalPNG {
            entries.append((name: "scan_normal.png", data: normalPNG))
        }
        let archive = Self.makeUSDZArchive(entries: entries)
        try archive.write(to: usdzURL, options: .atomic)
    }

    /// The Y-up translation that puts the floor at `Y = 0` and centers the X/Z bounds on the origin.
    ///
    /// The floor is the area-weighted 5th percentile height of upward-facing vertices (Y-up normal
    /// `y > 0.7`), which ignores stray points below the floor and doesn't depend on how densely the
    /// floor is tessellated. With too few upward-facing vertices it falls back to the lowest point.
    func floorRecenteringOffset() -> SIMD3<Float> {
        let positions = mesh.positions
        guard !positions.isEmpty else { return .zero }
        var minBound = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxBound = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for p in positions {
            let yUp = SIMD3<Float>(p.x, -p.y, -p.z)
            minBound = simd_min(minBound, yUp)
            maxBound = simd_max(maxBound, yUp)
        }

        // A third of each incident triangle's area per vertex.
        var vertexArea = [Float](repeating: 0, count: positions.count)
        var totalArea: Float = 0
        for t in 0..<mesh.triangleCount {
            let i0 = Int(mesh.indices[t * 3]), i1 = Int(mesh.indices[t * 3 + 1]), i2 = Int(mesh.indices[t * 3 + 2])
            guard i0 < positions.count, i1 < positions.count, i2 < positions.count else { continue }
            let area = simd_length(simd_cross(positions[i1] - positions[i0], positions[i2] - positions[i0])) / 2
            vertexArea[i0] += area / 3; vertexArea[i1] += area / 3; vertexArea[i2] += area / 3
            totalArea += area
        }
        var upward: [(y: Float, weight: Float)] = []
        var upwardArea: Float = 0
        if mesh.normals.count == positions.count {
            for (i, n) in mesh.normals.enumerated() where -n.y > 0.7 {
                upward.append((-positions[i].y, vertexArea[i]))
                upwardArea += vertexArea[i]
            }
        }
        var floorY = minBound.y
        if upward.count >= 16, upwardArea > 0.01 * totalArea {
            upward.sort { $0.y < $1.y }
            let threshold = upwardArea * 0.05
            var cumulative: Float = 0
            for sample in upward {
                cumulative += sample.weight
                floorY = sample.y
                if cumulative >= threshold { break }
            }
        }
        return SIMD3(-(minBound.x + maxBound.x) / 2, -floorY, -(minBound.z + maxBound.z) / 2)
    }

    func makeUSDA(recenterToFloor: Bool = true) -> String {
        let includeNormalMap = normalRGBA != nil
        let offset = recenterToFloor ? floorRecenteringOffset() : .zero
        var minBound = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxBound = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for p in mesh.positions {
            let yUp = SIMD3<Float>(p.x, -p.y, -p.z) + offset
            minBound = simd_min(minBound, yUp)
            maxBound = simd_max(maxBound, yUp)
        }

        let triCount = mesh.triangleCount
        var usda = String()
        usda.reserveCapacity(mesh.positions.count * 64 + uvs.count * 26 + mesh.indices.count * 10 + 2560)
        usda += """
            #usda 1.0
            (
                defaultPrim = "Scan"
                metersPerUnit = 1
                upAxis = "Y"
            )

            def Xform "Scan" (
                assetInfo = {
                    string name = "Scan"
                }
                kind = "component"
            )
            {
                def Mesh "Mesh" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    uniform bool doubleSided = 1
                    float3[] extent = [(\(String(format: "%.5f, %.5f, %.5f", minBound.x, minBound.y, minBound.z))), (\(String(format: "%.5f, %.5f, %.5f", maxBound.x, maxBound.y, maxBound.z)))]
                    int[] faceVertexCounts = [
            """
        for i in 0..<triCount {
            if i > 0 { usda += "," }
            usda += "3"
        }
        usda += "]\n        int[] faceVertexIndices = ["
        for i in mesh.indices.indices {
            if i > 0 { usda += "," }
            usda += String(mesh.indices[i])
        }
        usda += "]\n        rel material:binding = </Scan/Materials/ScanMaterial>\n"
        usda += "        normal3f[] normals = ["
        for (i, n) in mesh.normals.enumerated() {
            if i > 0 { usda += "," }
            usda += String(format: "(%.5f,%.5f,%.5f)", n.x, -n.y, -n.z)
        }
        usda += "] (\n            interpolation = \"vertex\"\n        )\n"
        usda += "        point3f[] points = ["
        for (i, p) in mesh.positions.enumerated() {
            if i > 0 { usda += "," }
            usda += String(format: "(%.5f,%.5f,%.5f)", p.x + offset.x, -p.y + offset.y, -p.z + offset.z)
        }
        usda += "]\n        texCoord2f[] primvars:st = ["
        for (i, uv) in uvs.enumerated() {
            if i > 0 { usda += "," }
            usda += String(format: "(%.5f,%.5f)", uv.x, uv.y)
        }
        let normalInput = includeNormalMap
            ? "\n                            normal3f inputs:normal.connect = </Scan/Materials/ScanMaterial/NormalTexture.outputs:rgb>"
            : ""
        let normalShader = includeNormalMap ? """

                        def Shader "NormalTexture"
                        {
                            uniform token info:id = "UsdUVTexture"
                            asset inputs:file = @scan_normal.png@
                            float4 inputs:bias = (-1, -1, -1, 0)
                            float4 inputs:scale = (2, 2, 2, 1)
                            token inputs:sourceColorSpace = "raw"
                            float2 inputs:st.connect = </Scan/Materials/ScanMaterial/STReader.outputs:result>
                            token inputs:wrapS = "clamp"
                            token inputs:wrapT = "clamp"
                            float3 outputs:rgb
                        }
            """ : ""
        usda += """
            ] (
                        interpolation = "faceVarying"
                    )
                    uniform token subdivisionScheme = "none"
                }

                def Scope "Materials"
                {
                    def Material "ScanMaterial"
                    {
                        token outputs:surface.connect = </Scan/Materials/ScanMaterial/PreviewSurface.outputs:surface>

                        def Shader "PreviewSurface"
                        {
                            uniform token info:id = "UsdPreviewSurface"
                            color3f inputs:diffuseColor.connect = </Scan/Materials/ScanMaterial/DiffuseTexture.outputs:rgb>\(normalInput)
                            float inputs:metallic = 0
                            float inputs:roughness = 0.85
                            token outputs:surface
                        }

                        def Shader "STReader"
                        {
                            uniform token info:id = "UsdPrimvarReader_float2"
                            string inputs:varname = "st"
                            float2 outputs:result
                        }

                        def Shader "DiffuseTexture"
                        {
                            uniform token info:id = "UsdUVTexture"
                            asset inputs:file = @scan.png@
                            token inputs:sourceColorSpace = "sRGB"
                            float2 inputs:st.connect = </Scan/Materials/ScanMaterial/STReader.outputs:result>
                            token inputs:wrapS = "clamp"
                            token inputs:wrapT = "clamp"
                            float3 outputs:rgb
                        }\(normalShader)
                    }
                }
            }
            """
        return usda
    }

    /// Writes a 64-byte-aligned, uncompressed (store-only) ZIP archive conforming to the USDZ specification.
    private static func makeUSDZArchive(entries: [(name: String, data: Data)]) -> Data {
        func appendLE16(_ v: UInt16, to data: inout Data) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func appendLE32(_ v: UInt32, to data: inout Data) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func crc32Checksum(_ bytes: Data) -> UInt32 {
            bytes.withUnsafeBytes { raw -> UInt32 in
                guard let base = raw.bindMemory(to: Bytef.self).baseAddress else { return 0 }
                var crc: uLong = zlib.crc32(0, nil, 0)
                var offset = 0
                while offset < bytes.count {
                    let chunk = min(bytes.count - offset, Int(uInt.max))
                    crc = zlib.crc32(crc, base + offset, uInt(chunk))
                    offset += chunk
                }
                return UInt32(truncatingIfNeeded: crc)
            }
        }

        let estimatedPayload = entries.reduce(0) { $0 + $1.data.count + 128 }
        var archive = Data()
        archive.reserveCapacity(estimatedPayload)
        var centralDirectory = Data()

        for entry in entries {
            let nameBytes = Data(entry.name.utf8)
            let checksum = crc32Checksum(entry.data)
            let size = UInt32(entry.data.count)
            let localHeaderOffset = UInt32(archive.count)

            // Pad extra field so payload data begins on a 64-byte boundary (USDZ requirement).
            let headerEnd = archive.count + 30 + nameBytes.count
            let remainder = headerEnd % 64
            let extraLength = remainder == 0 ? 0 : (64 - remainder)

            // Local file header
            appendLE32(0x0403_4B50, to: &archive)
            appendLE16(20, to: &archive) // version needed
            appendLE16(0, to: &archive)  // flags
            appendLE16(0, to: &archive)  // compression: store
            appendLE16(0, to: &archive)  // mod time
            appendLE16(0, to: &archive)  // mod date
            appendLE32(checksum, to: &archive)
            appendLE32(size, to: &archive)
            appendLE32(size, to: &archive)
            appendLE16(UInt16(nameBytes.count), to: &archive)
            appendLE16(UInt16(extraLength), to: &archive)
            archive.append(nameBytes)
            if extraLength > 0 { archive.append(Data(count: extraLength)) }
            archive.append(entry.data)

            // Central directory entry
            appendLE32(0x0201_4B50, to: &centralDirectory)
            appendLE16(20, to: &centralDirectory) // version made by
            appendLE16(20, to: &centralDirectory) // version needed
            appendLE16(0, to: &centralDirectory)  // flags
            appendLE16(0, to: &centralDirectory)  // compression: store
            appendLE16(0, to: &centralDirectory)  // mod time
            appendLE16(0, to: &centralDirectory)  // mod date
            appendLE32(checksum, to: &centralDirectory)
            appendLE32(size, to: &centralDirectory)
            appendLE32(size, to: &centralDirectory)
            appendLE16(UInt16(nameBytes.count), to: &centralDirectory)
            appendLE16(0, to: &centralDirectory)  // extra length
            appendLE16(0, to: &centralDirectory)  // comment length
            appendLE16(0, to: &centralDirectory)  // disk start
            appendLE16(0, to: &centralDirectory)  // internal attrs
            appendLE32(0, to: &centralDirectory)  // external attrs
            appendLE32(localHeaderOffset, to: &centralDirectory)
            centralDirectory.append(nameBytes)
        }

        let centralOffset = UInt32(archive.count)
        let centralSize = UInt32(centralDirectory.count)
        archive.append(centralDirectory)

        // End of central directory record
        appendLE32(0x0605_4B50, to: &archive)
        appendLE16(0, to: &archive)
        appendLE16(0, to: &archive)
        appendLE16(UInt16(entries.count), to: &archive)
        appendLE16(UInt16(entries.count), to: &archive)
        appendLE32(centralSize, to: &archive)
        appendLE32(centralOffset, to: &archive)
        appendLE16(0, to: &archive)
        return archive
    }

    private func pngData(rgba: [UInt8], sRGB: Bool) throws -> Data {
        let data = NSMutableData()
        let colorSpace = sRGB
            ? CGColorSpace(name: CGColorSpace.sRGB)
            : CGColorSpace(name: CGColorSpace.linearSRGB)
        let alphaInfo: CGImageAlphaInfo = sRGB ? .premultipliedLast : .noneSkipLast
        guard textureWidth > 0, textureHeight > 0,
              rgba.count == textureWidth * textureHeight * 4,
              let colorSpace,
              let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(
                width: textureWidth, height: textureHeight,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: textureWidth * 4,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: alphaInfo.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ),
              let destination = CGImageDestinationCreateWithData(data as CFMutableData, UTType.png.identifier as CFString, 1, nil) else {
            throw ReconstructionError.invalidGeometry
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw ReconstructionError.invalidGeometry
        }
        return data as Data
    }
}
