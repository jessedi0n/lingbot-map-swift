import Foundation
import Testing
import simd
@testable import LingBotMapCore

/// Builds Gaussian splats from synthetic room corners and checks the `.splat` and 3DGS `.ply` exports.
@Suite struct GaussianSplatTests {
    private static let back: Float = 2.5
    private static let right: Float = 1.3

    /// Renders exact depth of a back wall (z = 2.5) and a right wall (x = 1.3), registers
    /// three windows, and returns the refined fusion.
    private static func cornerFusion() async throws -> ScanFusion {
        try await cornerScene().fusion
    }

    /// The refined corner fusion and its camera frames.
    private static func cornerScene() async throws -> (fusion: ScanFusion, frames: [ScanFrame]) {
        let side = ModelInput.previewSide
        let intrinsics = SIMD4<Float>(210, 210, 111.5, 111.5)
        let cameras = (0..<9).map { index -> simd_float4x4 in
            var transform = simd_float4x4(simd_quatf(angle: -0.05 + 0.02 * Float(index), axis: SIMD3(0, 1, 0)))
            transform.columns.3 = SIMD4(-0.5 + 0.11 * Float(index), 0, 0, 1)
            return transform
        }
        var frames: [ScanFrame] = []
        var depths: [[Float]] = []
        for (id, camera) in cameras.enumerated() {
            var rgb = [UInt8](repeating: 255, count: side * side * 4)
            var depth = [Float](repeating: 0, count: side * side)
            for pixel in depth.indices {
                let ray = camera * SIMD4((Float(pixel % side) - 111.5) / 210, (Float(pixel / side) - 111.5) / 210, 1, 0)
                let origin = camera.columns.3
                var distance = ray.z > 0 ? (back - origin.z) / ray.z : .infinity
                if ray.x > 0 { distance = min(distance, (right - origin.x) / ray.x) }
                let point = origin + ray * distance
                depth[pixel] = distance
                // Checkered pattern with enough detail to triangulate.
                let checker = (Int(floor(point.x * 12)) + Int(floor(point.y * 12)) + Int(floor(point.z * 12))) & 1
                let value = UInt8(checker == 0 ? 60 : 200)
                rgb[pixel * 4] = value
                rgb[pixel * 4 + 1] = value / 2 + 40
                rgb[pixel * 4 + 2] = 255 - value
            }
            frames.append(ScanFrame(id: id, rgb: rgb, transform: camera, intrinsics: intrinsics))
            depths.append(depth)
        }
        let fusion = ScanFusion()
        for start in [0, 3, 6] {
            let observations = (start..<(start + 3)).map { index in
                DepthObservation(
                    rgb: frames[index].rgb, side: side, depth: depths[index],
                    confidence: [Float](repeating: 3, count: side * side),
                    translation: frames[index].position, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                    fieldOfView: SIMD2(1, 1)
                )
            }
            _ = try await fusion.add(frames: Array(frames[start..<(start + 3)]), depth: observations)
        }
        _ = try await fusion.refine()
        return (fusion, frames)
    }

    @Test func cornerProducesTangentAlignedDiscs() async throws {
        let fusion = try await Self.cornerFusion()
        let cloud = try await fusion.gaussianSplats(voxelSize: 0.03)
        #expect(cloud.count > 500, "\(cloud.count) splats")

        var onBack = 0, alignedBack = 0, onRight = 0, alignedRight = 0
        var backDepths: [Float] = []
        for splat in cloud.splats {
            #expect(splat.position.x.isFinite && splat.position.y.isFinite && splat.position.z.isFinite)
            #expect(abs(simd_length(splat.rotation.vector) - 1) < 1e-3)
            #expect(splat.scale.z < splat.scale.x && splat.scale.z < splat.scale.y)
            #expect(splat.scale.x > 0 && splat.scale.x <= 0.03 * 1.5 + 1e-6)
            #expect((0.02...0.99).contains(splat.opacity))
            let normal = splat.normal
            // Away from the corner edge, normals point straight at the cameras. Fusion's own
            // scale is within a few percent on this room, so the walls get a matching band.
            if abs(splat.position.z - Self.back) < 0.08, splat.position.x < Self.right - 0.15 {
                onBack += 1
                backDepths.append(splat.position.z)
                if normal.z < -0.95 { alignedBack += 1 }
            } else if abs(splat.position.x - Self.right) < 0.05, splat.position.z < Self.back - 0.15 {
                onRight += 1
                if normal.x < -0.95 { alignedRight += 1 }
            }
        }
        #expect(onBack > 200 && onRight > 20, "back \(onBack), right \(onRight)")
        #expect(Float(alignedBack) >= 0.95 * Float(onBack), "\(alignedBack) of \(onBack) back-wall splats face the camera")
        #expect(Float(alignedRight) >= 0.9 * Float(onRight), "\(alignedRight) of \(onRight) right-wall splats face the camera")

        let surfaceDistance = cloud.splats.map { splat in
            min(abs(splat.position.z - Self.back), abs(splat.position.x - Self.right))
        }.sorted()
        #expect(surfaceDistance[surfaceDistance.count / 2] < 0.04, "median off-surface \(surfaceDistance[surfaceDistance.count / 2])")
        // The back wall stays flat: splats lie within a thin slab around their median depth.
        backDepths.sort()
        let median = backDepths[backDepths.count / 2]
        let spread = backDepths.map { abs($0 - median) }.sorted()
        #expect(spread[spread.count * 9 / 10] < 0.015, "90th percentile back-wall spread \(spread[spread.count * 9 / 10])")

        let opacities = cloud.splats.map(\.opacity).sorted()
        #expect(opacities[opacities.count / 2] > 0.5, "median opacity \(opacities[opacities.count / 2])")
        // Colors come from the checkered views, not a gray fallback.
        let reds = Set(cloud.splats.map { $0.color.x / 32 })
        #expect(reds.count >= 3, "red levels \(reds.sorted())")
        let blueMatchesRed = cloud.splats.filter { Int($0.color.x) + Int($0.color.z) >= 230 && Int($0.color.x) + Int($0.color.z) <= 280 }
        #expect(Float(blueMatchesRed.count) > 0.8 * Float(cloud.count), "complementary red and blue")
    }

    private static let sample = GaussianSplatCloud(splats: [
        GaussianSplat(position: SIMD3(1, 2, 3), scale: SIMD3(0.01, 0.01, 0.001),
                      rotation: simd_quatf(angle: 0.4, axis: simd_normalize(SIMD3(1, 2, 3))),
                      color: SIMD3(255, 128, 0), opacity: 0.5),
        GaussianSplat(position: SIMD3(-0.5, 0.25, 4), scale: SIMD3(0.02, 0.03, 0.002),
                      rotation: simd_quatf(angle: 2.5, axis: SIMD3(0, 1, 0)),
                      color: SIMD3(10, 20, 30), opacity: 0.9),
        GaussianSplat(position: SIMD3(0, -1, 2), scale: SIMD3(0.005, 0.005, 0.0005),
                      rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                      color: SIMD3(0, 0, 0), opacity: 1),
    ])

    /// One shared sampler and one set of consensus depths give exactly the separate results.
    @Test func finalSurfacesMatchSeparateCalls() async throws {
        let (fusion, frames) = try await Self.cornerScene()
        // Upscaled HEIC frames stand in for the app's 1024 px keyframes.
        let keyframes = try frames.map { frame in
            let side = frame.side * 2
            var rgba = [UInt8](repeating: 255, count: side * side * 4)
            for y in 0..<side {
                for x in 0..<side {
                    let source = ((y / 2) * frame.side + x / 2) * 4, target = (y * side + x) * 4
                    for channel in 0..<3 { rgba[target + channel] = frame.rgb[source + channel] }
                }
            }
            return try KeyframeImage.encode(frameID: frame.id, rgba: rgba, side: side)
        }
        let textured = try await fusion.texturedMesh(voxelSize: 0.03, keyframes: keyframes)
        let splats = try await fusion.gaussianSplats(voxelSize: 0.03, keyframes: keyframes)
        let shared = try await fusion.finalSurfaces(voxelSize: 0.03, splatVoxelSize: 0.03, keyframes: keyframes)

        #expect(textured.mesh.triangleCount > 1_000 && splats.count > 500)
        #expect(shared.textured.mesh.positions == textured.mesh.positions)
        #expect(shared.textured.mesh.normals == textured.mesh.normals)
        #expect(shared.textured.mesh.colors == textured.mesh.colors)
        #expect(shared.textured.mesh.indices == textured.mesh.indices)
        #expect(shared.textured.uvs == textured.uvs)
        #expect(shared.textured.textureWidth == textured.textureWidth && shared.textured.textureHeight == textured.textureHeight)
        #expect(shared.textured.textureRGBA == textured.textureRGBA)
        #expect(shared.splats.plyData() == splats.plyData())
        // The keyframes, not the model inputs, colored the splats.
        #expect(try await fusion.gaussianSplats(voxelSize: 0.03).plyData() != splats.plyData())
    }

    private static func float(_ data: Data, _ offset: Int) -> Float {
        Float(bitPattern: data.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) })
    }

    @Test func splatBinaryLayout() throws {
        let data = Self.sample.splatData()
        #expect(data.count == 32 * Self.sample.count)
        let bytes = [UInt8](data)
        // Sorted by volume × opacity, largest first: 2nd, 1st, 3rd.
        let order = [1, 0, 2]
        var previous = Float.infinity
        for (slot, index) in order.enumerated() {
            let splat = Self.sample.splats[index]
            let base = slot * 32
            let position = SIMD3(Self.float(data, base), Self.float(data, base + 4), Self.float(data, base + 8))
            #expect(position == SIMD3(splat.position.x, -splat.position.y, -splat.position.z))
            let scale = SIMD3(Self.float(data, base + 12), Self.float(data, base + 16), Self.float(data, base + 20))
            #expect(scale == splat.scale)
            #expect(SIMD3(bytes[base + 24], bytes[base + 25], bytes[base + 26]) == splat.color)
            #expect(bytes[base + 27] == UInt8((splat.opacity * 255).rounded()))
            let importance = scale.x * scale.y * scale.z * Float(bytes[base + 27]) / 255
            #expect(importance <= previous)
            previous = importance

            let encoded = (0..<4).map { (Float(bytes[base + 28 + $0]) - 128) / 128 }
            #expect(encoded[0] >= 0)
            let decoded = simd_quatf(ix: encoded[1], iy: encoded[2], iz: encoded[3], r: encoded[0]).normalized
            // Y up: the decoded rotation equals the scene rotation turned half a turn about X.
            let flip = SIMD3<Float>(1, -1, -1)
            for axis in [SIMD3<Float>(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)] {
                let expected = splat.rotation.act(axis) * flip
                #expect(simd_distance(decoded.act(axis), expected) < 0.03, "axis \(axis)")
            }
        }
    }

    @Test func gaussianPLYLayout() throws {
        let data = Self.sample.plyData()
        let marker = Data("end_header\n".utf8)
        let headerEnd = try #require(data.range(of: marker)).upperBound
        let header = String(decoding: data[..<headerEnd], as: UTF8.self)
        #expect(header.hasPrefix("ply\nformat binary_little_endian 1.0\nelement vertex 3\n"))
        let properties = header.split(separator: "\n").filter { $0.hasPrefix("property") }
        #expect(properties == [
            "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ].map { "property float \($0)" })
        #expect(data.count - headerEnd == 68 * Self.sample.count)

        for (index, splat) in Self.sample.splats.enumerated() {
            let base = headerEnd + index * 68
            let values = (0..<17).map { Self.float(data, base + $0 * 4) }
            #expect(SIMD3(values[0], values[1], values[2]) == SIMD3(splat.position.x, -splat.position.y, -splat.position.z))
            // SH0 round-trip back to 8-bit sRGB.
            let c0: Float = 0.28209479177387814
            for channel in 0..<3 {
                let restored = (values[6 + channel] * c0 + 0.5) * 255
                #expect(abs(restored - Float(splat.color[channel])) < 1e-3)
            }
            let opacity = 1 / (1 + exp(-values[9]))
            #expect(abs(opacity - min(splat.opacity, 1 - 1e-4)) < 1e-4)
            #expect(abs(exp(values[10]) - splat.scale.x) < 1e-6)
            #expect(abs(exp(values[11]) - splat.scale.y) < 1e-6)
            #expect(abs(exp(values[12]) - splat.scale.z) < 1e-6)
            let rotation = simd_quatf(ix: values[14], iy: values[15], iz: values[16], r: values[13])
            #expect(abs(simd_length(rotation.vector) - 1) < 1e-5)
            #expect(rotation.real >= 0)
            let normal = rotation.act(SIMD3(0, 0, 1))
            #expect(simd_distance(normal, SIMD3(values[3], values[4], values[5])) < 1e-5)
            let sceneNormal = splat.normal
            #expect(simd_distance(normal, SIMD3(sceneNormal.x, -sceneNormal.y, -sceneNormal.z)) < 1e-5)
        }
    }

    @Test func emptyCloudExportsHeaderOnly() {
        let empty = GaussianSplatCloud(splats: [])
        #expect(empty.isEmpty && empty.count == 0)
        #expect(empty.splatData().isEmpty)
        #expect(String(decoding: empty.plyData(), as: UTF8.self).contains("element vertex 0\n"))
    }

    @Test func splatDataRoundTrips() throws {
        let data = Self.sample.splatData()
        let loaded = try GaussianSplatCloud(splatData: data)
        #expect(loaded.count == Self.sample.count)
        // `splatData()` orders by importance (index 1, 0, 2); compare each against its source splat.
        let expectedOrder = [Self.sample.splats[1], Self.sample.splats[0], Self.sample.splats[2]]
        for (actual, expected) in zip(loaded.splats, expectedOrder) {
            #expect(simd_distance(actual.position, expected.position) < 1e-6)
            #expect(simd_distance(actual.scale, expected.scale) < 1e-6)
            #expect(actual.color == expected.color)
            #expect(abs(actual.opacity - expected.opacity) < 0.01)
            #expect(abs(simd_dot(actual.normal, expected.normal)) > 0.999)
        }
        #expect(throws: ReconstructionError.self) {
            _ = try GaussianSplatCloud(splatData: Data([0, 1, 2]))
        }
    }

    @Test func pointCloudAndMeshPLYRoundTrip() throws {
        let points: [ColoredPoint] = (0..<120).map { i in
            let x = Float(i) * 0.01
            let y = -Float(i % 10) * 0.05
            let z = Float(1.5) + Float(i % 5) * 0.1
            let r = UInt8(i % 256)
            let g = UInt8((i * 3) % 256)
            let b = UInt8((i * 7) % 256)
            return ColoredPoint(position: SIMD3<Float>(x, y, z), rgb: SIMD3<UInt8>(r, g, b))
        }
        let cloud = try PointCloud(points: points)
        let restoredCloud = try PointCloud(plyData: try cloud.plyData())
        #expect(restoredCloud.points.count == cloud.points.count)
        for (a, b) in zip(restoredCloud.points, cloud.points) {
            #expect(a.position == b.position)
            #expect(a.rgb == b.rgb)
        }

        var mesh = Mesh()
        mesh.positions = [SIMD3(0, 0, 1), SIMD3(1, 0, 1), SIMD3(0, -1, 2)]
        mesh.normals = [SIMD3(0, 0, -1), SIMD3(0, 0, -1), SIMD3(0, 1, 0)]
        mesh.colors = [SIMD3(255, 0, 0), SIMD3(0, 255, 0), SIMD3(0, 0, 255)]
        mesh.indices = [0, 1, 2]
        let restoredMesh = try Mesh(plyData: try mesh.plyData())
        #expect(restoredMesh.positions == mesh.positions)
        #expect(restoredMesh.normals == mesh.normals)
        #expect(restoredMesh.colors == mesh.colors)
        #expect(restoredMesh.indices == mesh.indices)

        #expect(throws: ReconstructionError.self) {
            _ = try Mesh(plyData: Data("not a ply".utf8))
        }
    }
}
