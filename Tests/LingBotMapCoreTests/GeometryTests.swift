import Foundation
import Testing
import simd
@testable import LingBotMapCore

struct GeometryTests {
    private let calibration = SIMD4<Float>(190, 170, 105, 117)

    @Test(arguments: [0, 90, 180, 270])
    func cameraRaysAgreeAfterRotation(degrees: Int) {
        let pixel = SIMD2(95, 140)
        let ray = SIMD4((Float(pixel.x) - calibration.z) / calibration.x,
                        (Float(pixel.y) - calibration.w) / calibration.y, 1, 0)
        let orientation = ImageOrientation(degrees: Double(degrees))
        let rotated = orientation.pixel(x: pixel.x, y: pixel.y, last: ModelInput.previewSide - 1)
        let intrinsics = orientation.intrinsics(calibration, side: ModelInput.previewSide)
        let rotatedRay = SIMD4((Float(rotated.x) - intrinsics.z) / intrinsics.x,
                               (Float(rotated.y) - intrinsics.w) / intrinsics.y, 1, 0)
        #expect(simd_length(orientation.cameraToSensorAxes * rotatedRay - ray) < 0.0001)
    }

    /// A tilted phone still gives a level scene with the first heading forward.
    @Test(arguments: [0, 90, 180, 270], [-1.55, -0.6, 0, 0.6, 1.55] as [Float])
    func sceneIsLevel(degrees: Int, pitch: Float) {
        let axes = ImageOrientation(degrees: Double(degrees)).cameraToSensorAxes
        let heading: Float = 0.8
        let upright = simd_float4x4(simd_quatf(angle: heading, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: pitch, axis: SIMD3(1, 0, 0)))
            * simd_float4x4(diagonal: SIMD4(1, -1, -1, 1))
        // The sensor is turned relative to the upright image.
        var sensor = upright * axes.inverse
        sensor.columns.3 = SIMD4(1, 2, 3, 1)
        let view = sensor * axes
        let scene = SceneAxes.worldToScene(firstView: view)
        #expect(simd_length(scene * SIMD4<Float>(0, 1, 0, 0) - SIMD4(0, -1, 0, 0)) < 0.001)
        #expect(simd_length(scene * SIMD4<Float>(-sin(heading), 0, -cos(heading), 0) - SIMD4(0, 0, 1, 0)) < 0.001)
        #expect(simd_length(scene * view.columns.3 - SIMD4(0, 0, 0, 1)) < 0.001)
        #expect(abs(scene.determinant - 1) < 0.001)
    }

    @Test func frameWindowsKeepNeighborsTogether() {
        var windows = FrameWindows()
        for id in 0..<8 {
            windows.append(ScanFrame(id: id, rgb: [], transform: matrix_identity_float4x4, intrinsics: calibration))
        }
        // The live preview starts with the first views.
        #expect(windows.next(finishing: false)?.map(\.id) == [0, 1, 2])
        // Finishing continues from there and includes the last unmatched view.
        #expect(windows.next(finishing: true)?.map(\.id) == [2, 3, 4])
        #expect(windows.next(finishing: true)?.map(\.id) == [4, 5, 6])
        #expect(windows.next(finishing: true)?.map(\.id) == [5, 6, 7])
        #expect(windows.next(finishing: true) == nil)
    }

    @Test func resizedFrameKeepsPixelCenters() {
        let frame = ScanFrame(id: 0, rgb: [], side: 224, transform: matrix_identity_float4x4, intrinsics: SIMD4(200, 200, 111.5, 111.5))
        let resized = frame.resized(rgb: [], side: 392)
        #expect(resized.side == 392)
        #expect(abs(resized.intrinsics.z - 195.5) < 0.0001)
        #expect(abs(resized.intrinsics.x - 350) < 0.0001)
    }

    @Test func plyIsYUp() throws {
        let points = (0..<100).map { ColoredPoint(position: SIMD3(Float($0), 2, 3), rgb: SIMD3(1, 2, 3)) }
        let data = try PointCloud(points: points).plyData()
        let header = "end_header\n"
        let start = try #require(data.range(of: Data(header.utf8))).upperBound
        let y = data[(start + 4)..<(start + 8)].withUnsafeBytes { Float(bitPattern: UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))) }
        #expect(y == -2)
        #expect(data.count == start + 100 * 15)
    }

    @Test func tooFewPointsAreRejected() {
        #expect(throws: ReconstructionError.self) {
            try PointCloud(points: [ColoredPoint(position: .zero, rgb: .zero)])
        }
    }
}

struct ScanRecordingTests {
    @Test func roundTrips() throws {
        var transform = simd_float4x4(simd_quatf(angle: 0.3, axis: SIMD3(0, 1, 0)))
        transform.columns.3 = SIMD4(1, 2, 3, 1)
        let preview = (0..<2).map { id in
            ScanFrame(id: id, rgb: (0..<(224 * 224 * 4)).map { UInt8(truncatingIfNeeded: $0 + id) },
                      transform: transform, intrinsics: SIMD4(200, 201, 111.5, 112.5))
        }
        let detail = preview.map { $0.resized(rgb: [UInt8](repeating: UInt8($0.id), count: 392 * 392 * 4), side: 392) }
        let data = try ScanRecording(preview: preview, detail: detail).data()
        #expect(data.starts(with: Data("LINGBOT-SCAN 1\n".utf8)))
        let decoded = try ScanRecording(data: data)
        #expect(decoded.preview.map(\.size) == [ModelInput.previewSize, ModelInput.previewSize])
        #expect(decoded.detail.map(\.size) == [ModelInput.detailSize, ModelInput.detailSize])
        #expect(decoded.preview.map(\.rgb) == preview.map(\.rgb))
        #expect(decoded.detail.map(\.rgb) == detail.map(\.rgb))
        #expect(decoded.detail[1].intrinsics == detail[1].intrinsics)
        #expect(decoded.preview[0].transform == transform)
    }
}

struct FrameWindowsTests {
    private func frames(_ count: Int) -> [ScanFrame] {
        (0..<count).map { ScanFrame(id: $0, rgb: [], transform: matrix_identity_float4x4, intrinsics: .zero) }
    }

    @Test func disjointWindowsUseEachViewOnce() {
        #expect(FrameWindows.disjoint(frames(9)).map { $0.map(\.id) } == [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    }

    @Test func lastDisjointWindowReachesBack() {
        #expect(FrameWindows.disjoint(frames(7)).map { $0.map(\.id) } == [[0, 1, 2], [3, 4, 5], [4, 5, 6]])
        #expect(FrameWindows.disjoint(frames(2)).isEmpty)
    }

    @Test func coveringWindowsShareOneView() {
        #expect(FrameWindows.covering(frames(8)).map { $0.map(\.id) } == [[0, 1, 2], [2, 3, 4], [4, 5, 6], [5, 6, 7]])
        #expect(FrameWindows.covering(frames(9)).map { $0.map(\.id) } == [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]])
        #expect(FrameWindows.covering(frames(2)).isEmpty)
    }

    /// A live preview that keeps up uses every view, in windows that share a view.
    @Test func liveWindowsKeepingUpUseEveryView() {
        var windows = FrameWindows()
        var result: [[Int]] = []
        for frame in frames(9) {
            windows.append(frame)
            if let window = windows.next(finishing: false) { result.append(window.map(\.id)) }
        }
        #expect(result == [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]])
    }

    /// Five views arrive per window. The preview used to take the newest window and leave the
    /// others waiting until the scan stopped. Now each window moves on to the newest views but
    /// skips at most two views, so no stretch of the scan goes missing.
    @Test func liveWindowsFallingBehindStayCurrentWithoutLongGaps() {
        var windows = FrameWindows()
        var result: [[Int]] = []
        let all = frames(43)
        for (index, frame) in all.enumerated() {
            windows.append(frame)
            if index % 5 == 2, let window = windows.next(finishing: false) { result.append(window.map(\.id)) }
        }
        #expect(result.first == [0, 1, 2])
        for window in result { #expect(window == [window[0], window[0] + 1, window[0] + 2]) }
        for (previous, window) in zip(result, result.dropFirst()) {
            #expect(window[0] > previous[2] - 1)
            #expect(window[0] - previous[2] - 1 <= FrameWindows.defaultMaximumLiveGap)
        }
        // The preview reached the newest view; nothing waits for the end of the scan.
        #expect(result.last?.last == all.count - 1)
        #expect(windows.backlog == 0 && windows.pendingCount == 0)
    }

    /// Three views per window: the preview keeps up by moving to the next three views.
    @Test func liveWindowsSlightlyBehindSkipNothing() {
        var windows = FrameWindows()
        var result: [[Int]] = []
        for (index, frame) in frames(12).enumerated() {
            windows.append(frame)
            if index % 3 == 2, let window = windows.next(finishing: false) { result.append(window.map(\.id)) }
        }
        #expect(result == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    }

    /// Far behind, for example while the models load, the preview catches up a few views at a time.
    @Test func liveWindowsCatchUpWithinTheGapLimit() {
        var windows = FrameWindows()
        for frame in frames(3) { windows.append(frame) }
        #expect(windows.next(finishing: false)?.map(\.id) == [0, 1, 2])
        for frame in frames(14).dropFirst(3) { windows.append(frame) }
        #expect(windows.backlog == 11)
        #expect(windows.next(finishing: false)?.map(\.id) == [5, 6, 7])
        #expect(windows.next(finishing: false)?.map(\.id) == [10, 11, 12])
        // One view later than the last window: waits for a second one.
        #expect(windows.next(finishing: false) == nil)
        #expect(windows.backlog == 1)
    }

    @Test func liveWindowsWaitForTwoNewViews() {
        var windows = FrameWindows()
        for frame in frames(3) { windows.append(frame) }
        #expect(windows.next(finishing: false)?.map(\.id) == [0, 1, 2])
        windows.append(frames(4)[3])
        #expect(windows.backlog == 1)
        #expect(windows.next(finishing: false) == nil)
        // Finishing still maps the single remaining view.
        #expect(windows.next(finishing: true)?.map(\.id) == [1, 2, 3])
    }

    @Test func streamingQueueKeepingUpUsesEveryFrame() {
        var queue = StreamingQueue()
        var popped: [Int] = []
        for frame in frames(6) {
            queue.append(frame)
            if let next = queue.next(finishing: false) { popped.append(next.id) }
        }
        #expect(popped == [0, 1, 2, 3, 4, 5])
        #expect(queue.pendingCount == 0)
    }

    @Test func streamingQueueFallingBehindSkipsWithinGapLimit() {
        var queue = StreamingQueue(maximumLiveGap: 2)
        for frame in frames(10) { queue.append(frame) }
        var popped: [Int] = []
        while let next = queue.next(finishing: false) { popped.append(next.id) }
        // Keeps frame 0 as the anchor, then steps by at most 3 (gap of 2) until reaching the newest.
        #expect(popped == [0, 3, 6, 9])
        for pair in zip(popped, popped.dropFirst()) {
            #expect(pair.1 - pair.0 - 1 <= 2)
        }
    }

    @Test func streamingQueueFinishingReturnsEveryRemainingFrame() {
        var queue = StreamingQueue(maximumLiveGap: 2)
        queue.append(contentsOf: frames(5))
        var popped: [Int] = []
        while let next = queue.next(finishing: true) { popped.append(next.id) }
        #expect(popped == [0, 1, 2, 3, 4])
    }
}

struct TSDFTests {
    /// A flat wall 2 m in front of the camera becomes a flat mesh at 2 m.
    @Test func meshesAPlane() throws {
        let side = ModelInput.previewSide
        let intrinsics = SIMD4<Float>(200, 200, Float(side - 1) / 2, Float(side - 1) / 2)
        let frame = ScanFrame(id: 0, rgb: [UInt8](repeating: 128, count: side * side * 4),
                              transform: matrix_identity_float4x4, intrinsics: intrinsics)
        // Depth along Z is the same everywhere on a wall facing the camera.
        let observation = DepthObservation(
            rgb: frame.rgb, side: side, depth: [Float](repeating: 2, count: side * side),
            confidence: [Float](repeating: 3, count: side * side), translation: .zero,
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
        )
        let estimate = DepthEstimate(image: MatchImage(frame), depth: observation, window: 0,
                                     correction: DepthCorrection(side: side, scale: 1), anchors: [], isAnchored: true)
        var volume = TSDFVolume(voxelSize: 0.02)
        volume.integrate(estimate)
        let mesh = volume.mesh()
        #expect(mesh.triangleCount > 1_000)
        let depths = mesh.positions.map(\.z).sorted()
        #expect(abs(depths[depths.count / 2] - 2) < 0.01)
        #expect(depths[depths.count * 95 / 100] - depths[depths.count * 5 / 100] < 0.02)
        let ply = try mesh.plyData()
        #expect(ply.count > mesh.triangleCount * 13)
    }

    /// Empty-space rays looking past a nearer surface must not smear their background color onto it.
    @Test func emptySpaceRaysDoNotSmearSurfaceColor() {
        let side = ModelInput.previewSide
        let intrinsics = SIMD4<Float>(200, 200, Float(side - 1) / 2, Float(side - 1) / 2)
        // First view: bright red wall at 2.0 m.
        var redRGB = [UInt8](repeating: 255, count: side * side * 4)
        for p in 0..<(side * side) {
            redRGB[p * 4] = 240; redRGB[p * 4 + 1] = 20; redRGB[p * 4 + 2] = 20
        }
        let redFrame = ScanFrame(id: 0, rgb: redRGB, transform: matrix_identity_float4x4, intrinsics: intrinsics)
        let redObs = DepthObservation(
            rgb: redRGB, side: side, depth: [Float](repeating: 2, count: side * side),
            confidence: [Float](repeating: 3, count: side * side), translation: .zero,
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
        )
        let redEst = DepthEstimate(image: MatchImage(redFrame), depth: redObs, window: 0,
                                   correction: DepthCorrection(side: side, scale: 1), anchors: [], isAnchored: true)

        // Second view: blue background at 4.0 m (well beyond the 2.0 m surface's truncation band).
        var blueRGB = [UInt8](repeating: 255, count: side * side * 4)
        for p in 0..<(side * side) {
            blueRGB[p * 4] = 20; blueRGB[p * 4 + 1] = 20; blueRGB[p * 4 + 2] = 240
        }
        let blueFrame = ScanFrame(id: 1, rgb: blueRGB, transform: matrix_identity_float4x4, intrinsics: intrinsics)
        let blueObs = DepthObservation(
            rgb: blueRGB, side: side, depth: [Float](repeating: 4, count: side * side),
            confidence: [Float](repeating: 3, count: side * side), translation: .zero,
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
        )
        let blueEst = DepthEstimate(image: MatchImage(blueFrame), depth: blueObs, window: 1,
                                    correction: DepthCorrection(side: side, scale: 1), anchors: [], isAnchored: true)

        var volume = TSDFVolume(voxelSize: 0.02)
        volume.integrate(redEst)
        volume.integrate(blueEst)
        // Check voxels on the 2.0 m wall (block z < 3.0 m): their color must stay red, not mixed with blue.
        let blockSize = volume.voxelSize * Float(TSDFVolume.blockSide)
        let nearWall = volume.blocks
            .filter { Float($0.key.z) * blockSize < 3.0 }
            .values.flatMap { $0 }
            .filter { $0.weight > 0 && abs($0.distance) < 0.25 && $0.colorWeight > 0 }
        #expect(!nearWall.isEmpty)
        let redSurface = nearWall.filter { $0.color.x > 200 && $0.color.z < 60 }
        #expect(redSurface.count == nearWall.count)
    }

    @Test func bakesTextureAtlasAndExportsOBJ() throws {
        let side = ModelInput.previewSide
        let intrinsics = SIMD4<Float>(200, 200, Float(side - 1) / 2, Float(side - 1) / 2)
        // Checkerboard wall at 2.0 m so the baked texture must preserve distinct colors.
        var rgb = [UInt8](repeating: 255, count: side * side * 4)
        for row in 0..<side {
            for col in 0..<side {
                let p = (row * side + col) * 4
                let bright = ((row / 16) + (col / 16)).isMultiple(of: 2)
                rgb[p] = bright ? 230 : 30
                rgb[p + 1] = bright ? 190 : 60
                rgb[p + 2] = bright ? 40 : 210
            }
        }
        let frame = ScanFrame(id: 0, rgb: rgb, transform: matrix_identity_float4x4, intrinsics: intrinsics)
        let obs = DepthObservation(
            rgb: rgb, side: side, depth: [Float](repeating: 2, count: side * side),
            confidence: [Float](repeating: 3, count: side * side), translation: .zero,
            rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
        )
        let estimate = DepthEstimate(image: MatchImage(frame), depth: obs, window: 0,
                                     correction: DepthCorrection(side: side, scale: 1), anchors: [], isAnchored: true)
        var volume = TSDFVolume(voxelSize: 0.03)
        volume.integrate(estimate)
        var mesh = volume.mesh()
        let sampler = BestViewSampler(estimates: [estimate])
        sampler.colorVertices(of: &mesh)

        let textured = try TextureAtlasBuilder.build(mesh: mesh, sampler: sampler, atlasSize: 256)
        #expect(textured.uvs.count == mesh.indices.count)
        #expect(textured.uvs.allSatisfy { (0...1).contains($0.x) && (0...1).contains($0.y) })
        let nonZeroAlpha = stride(from: 3, to: textured.textureRGBA.count, by: 4).count { textured.textureRGBA[$0] == 255 }
        #expect(nonZeroAlpha > 500)

        let dir = FileManager.default.temporaryDirectory.appending(path: "lingbot-atlas-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let objURL = dir.appending(path: "wall.obj")
        try textured.writeOBJ(to: objURL)
        #expect(FileManager.default.fileExists(atPath: objURL.path(percentEncoded: false)))
        #expect(FileManager.default.fileExists(atPath: dir.appending(path: "wall.mtl").path(percentEncoded: false)))
        #expect(FileManager.default.fileExists(atPath: dir.appending(path: "wall.png").path(percentEncoded: false)))

        let usdzURL = dir.appending(path: "wall.usdz")
        try textured.writeUSDZ(to: usdzURL)
        let usdzSize = try FileManager.default.attributesOfItem(atPath: usdzURL.path(percentEncoded: false))[.size] as? Int ?? 0
        #expect(usdzSize > 1_000)

        // Verify KeyframeImage HEIC/JPEG round-trip and high-res sampler integration.
        let keyframe = try KeyframeImage.encode(frameID: 0, rgba: rgb, side: side)
        #expect(!keyframe.encodedData.isEmpty)
        let decoded = try #require(keyframe.decodeRGBA())
        #expect(decoded.count == rgb.count)
    }

    @Test func gutterDilationBleedsChartEdgeColors() {
        // One 4 × 4 chart in a 16 × 16 atlas.
        let size = 16
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        var filled = [UInt8](repeating: 0, count: size * size)
        for y in 6..<10 {
            for x in 6..<10 {
                let i = y * size + x
                rgba[i * 4] = 200; rgba[i * 4 + 1] = 100; rgba[i * 4 + 2] = 50; rgba[i * 4 + 3] = 255
                filled[i] = 1
            }
        }
        TextureAtlasBuilder.dilate(&rgba, filled: &filled, size: size, passes: 4)
        func pixel(_ x: Int, _ y: Int) -> SIMD4<UInt8> {
            let i = (y * size + x) * 4
            return SIMD4(rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])
        }
        // Edge neighbors, diagonal neighbors (8-connected), and texels four passes out take the chart color.
        for (x, y) in [(5, 7), (10, 8), (7, 5), (8, 10), (5, 5), (10, 10), (2, 7), (13, 8), (2, 2), (13, 13)] {
            #expect(pixel(x, y) == SIMD4(200, 100, 50, 255), "texel \(x), \(y)")
            #expect(filled[y * size + x] == 1)
        }
        // Five texels out stays empty.
        #expect(pixel(1, 7) == SIMD4(0, 0, 0, 0))
        #expect(filled[7 * size + 1] == 0)
    }

    @Test func atlasGutterMatchesChartEdge() throws {
        // A flat 20 cm quad facing the camera with a uniform vertex color and no camera views.
        var builder = GridMeshBuilder()
        builder.addGrid(n: 1, origin: SIMD3(0.01, 0.01, 2), u: SIMD3(0, 0.2, 0), v: SIMD3(0.2, 0, 0), color: SIMD3(180, 90, 30))
        let textured = try TextureAtlasBuilder.build(mesh: builder.mesh, sampler: BestViewSampler(estimates: []), atlasSize: 64)
        let size = textured.textureWidth
        #expect(TextureAtlasBuilder.gutterPasses >= 4)
        // The chart starts at the 4-texel padding; the gutter in front of it is bled with the chart edge color.
        let uvs = textured.uvs.map { SIMD2<Float>($0.x, 1 - $0.y) * Float(size) }
        let lo = uvs.reduce(SIMD2<Float>(repeating: .infinity)) { simd_min($0, $1) }
        let hi = uvs.reduce(SIMD2<Float>(repeating: -.infinity)) { simd_max($0, $1) }
        let chartLo = SIMD2<Int>(Int(lo.x.rounded(.down)), Int(lo.y.rounded(.down)))
        let chartHi = SIMD2<Int>(Int(hi.x.rounded(.down)), Int(hi.y.rounded(.down)))
        #expect(chartLo.x >= 4 && chartLo.y >= 4)
        let midY = (chartLo.y + chartHi.y) / 2
        let midX = (chartLo.x + chartHi.x) / 2
        for (x, y) in [(chartLo.x - 1, midY), (chartLo.x - 4, midY), (chartHi.x + 1, midY), (chartHi.x + 4, midY),
                       (midX, chartLo.y - 1), (midX, chartLo.y - 4), (chartLo.x - 3, chartLo.y - 3)] {
            let i = (y * size + x) * 4
            #expect(Array(textured.textureRGBA[i..<(i + 4)]) == [180, 90, 30, 255], "texel \(x), \(y)")
        }
    }

    @Test func usdzRestsOnTheFloor() throws {
        // A room corner in scene coordinates (Y down): floor 1.3 m below the camera, one wall, and a stray
        // floor vertex 10 cm too low that must not move the floor.
        var builder = GridMeshBuilder()
        builder.addGrid(n: 20, origin: SIMD3(0.5, 1.3, 1), u: SIMD3(0.06, 0, 0), v: SIMD3(0, 0, 0.06))
        builder.addGrid(n: 20, origin: SIMD3(0.5, 1.3, 1), u: SIMD3(0, -0.06, 0), v: SIMD3(0.06, 0, 0))
        var mesh = builder.mesh
        let stray = try #require(mesh.positions.firstIndex { abs($0.y - 1.3) < 1e-5 && abs($0.x - 1.1) < 1e-5 && abs($0.z - 1.6) < 1e-5 })
        mesh.positions[stray].y += 0.1
        #expect(mesh.normals.contains { $0.y < -0.99 })
        let textured = try TextureAtlasBuilder.build(mesh: mesh, sampler: BestViewSampler(estimates: []), atlasSize: 256)

        let usda = textured.makeUSDA(recenterToFloor: true)
        #expect(usda.contains("info:id = \"UsdUVTexture\""))
        #expect(usda.contains("string inputs:varname = \"st\""))
        let pointsStart = try #require(usda.range(of: "point3f[] points = ["))
        let pointsEnd = try #require(usda.range(of: "]", range: pointsStart.upperBound..<usda.endIndex))
        let points = usda[pointsStart.upperBound..<pointsEnd.lowerBound]
            .split(separator: ")").compactMap { tuple -> SIMD3<Float>? in
                let values = tuple.split { "(), ".contains($0) }.compactMap { Float($0) }
                return values.count == 3 ? SIMD3(values[0], values[1], values[2]) : nil
            }
        #expect(points.count == mesh.positions.count)
        let lo = points.reduce(SIMD3<Float>(repeating: .infinity)) { simd_min($0, $1) }
        let hi = points.reduce(SIMD3<Float>(repeating: -.infinity)) { simd_max($0, $1) }
        // Floor at Y = 0 (only the stray vertex dips below), X and Z centered on the origin.
        #expect(abs(lo.y + 0.1) < 1e-3)
        #expect(points.count { abs($0.y) < 1e-3 } >= 400)
        #expect(abs(hi.y - 1.2) < 1e-3)
        #expect(abs(lo.x + hi.x) < 1e-3 && abs(lo.z + hi.z) < 1e-3)
        #expect(usda.contains("float3[] extent = [(-0.60000, -0.10000, -0.60000), (0.60000, 1.20000, 0.60000)]"))

        // Without recentering the scan keeps its scene placement.
        #expect(textured.makeUSDA(recenterToFloor: false).contains("float3[] extent = [(0.50000, -1.40000, -2.20000), (1.70000, -0.10000, -1.00000)]"))

        let dir = FileManager.default.temporaryDirectory.appending(path: "lingbot-usdz-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let usdzURL = dir.appending(path: "room.usdz")
        try textured.writeUSDZ(to: usdzURL, recenterToFloor: true)
        #if os(macOS)
        let checker = URL(filePath: "/usr/bin/usdchecker")
        if FileManager.default.isExecutableFile(atPath: checker.path(percentEncoded: false)) {
            let process = Process()
            process.executableURL = checker
            process.arguments = ["--arkit", usdzURL.path(percentEncoded: false)]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
            let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            process.waitUntilExit()
            #expect(process.terminationStatus == 0, "\(output)")
            #expect(output.contains("Success"), "\(output)")
        }
        #endif
    }

    @Test func normalMapBakesDenseDetailAndPassesUSDChecker() throws {
        // Dense 16x16 grid with a gentle 1.5 cm sinusoidal wave (normals tilt across X and Y).
        let n = 16
        let step: Float = 0.02
        var densePositions: [SIMD3<Float>] = []
        var denseNormals: [SIMD3<Float>] = []
        var denseColors: [SIMD3<UInt8>] = []
        var denseIndices: [UInt32] = []
        for gy in 0...n {
            for gx in 0...n {
                let x = Float(gx) * step
                let y = Float(gy) * step
                let freq: Float = .pi * 6
                let amp: Float = 0.015
                let z = 2.0 + amp * sin(x * freq) * cos(y * freq)
                let dzdx = amp * freq * cos(x * freq) * cos(y * freq)
                let dzdy = -amp * freq * sin(x * freq) * sin(y * freq)
                // Surface faces -Z toward camera.
                let normal = simd_normalize(SIMD3<Float>(dzdx, dzdy, -1))
                densePositions.append(SIMD3(x, y, z))
                denseNormals.append(normal)
                denseColors.append(SIMD3(180, 180, 180))
            }
        }
        for gy in 0..<n {
            for gx in 0..<n {
                let a = UInt32(gy * (n + 1) + gx)
                let b = a + 1
                let c = a + UInt32(n + 1)
                let d = c + 1
                denseIndices.append(contentsOf: [a, b, d, a, d, c])
            }
        }
        var dense = Mesh()
        dense.positions = densePositions
        dense.normals = denseNormals
        dense.colors = denseColors
        dense.indices = denseIndices

        // Simplified 2-triangle flat quad covering the same footprint.
        let extent = Float(n) * step
        let flatNormal = SIMD3<Float>(0, 0, -1)
        var coarse = Mesh()
        coarse.positions = [
            SIMD3(0, 0, 2), SIMD3(extent, 0, 2),
            SIMD3(extent, extent, 2), SIMD3(0, extent, 2),
        ]
        coarse.normals = [flatNormal, flatNormal, flatNormal, flatNormal]
        coarse.colors = Array(repeating: SIMD3<UInt8>(180, 180, 180), count: 4)
        coarse.indices = [0, 1, 2, 0, 2, 3]

        let plain = try TextureAtlasBuilder.build(mesh: coarse, sampler: BestViewSampler(estimates: []), atlasSize: 128)
        #expect(plain.normalRGBA == nil)
        #expect(!plain.makeUSDA().contains("scan_normal.png"))

        let baked = try TextureAtlasBuilder.build(mesh: coarse, denseMesh: dense, sampler: BestViewSampler(estimates: []), atlasSize: 128)
        let normalBytes = try #require(baked.normalRGBA)
        #expect(normalBytes.count == 128 * 128 * 4)

        var tiltedCount = 0
        var minZ: UInt8 = 255
        for pixel in 0..<(128 * 128) {
            let r = normalBytes[pixel * 4]
            let g = normalBytes[pixel * 4 + 1]
            let b = normalBytes[pixel * 4 + 2]
            minZ = min(minZ, b)
            if abs(Int(r) - 128) >= 12 || abs(Int(g) - 128) >= 12 {
                tiltedCount += 1
            }
        }
        #expect(tiltedCount > 500)
        #expect(minZ >= 140)
        #expect(baked.makeUSDA().contains("scan_normal.png"))
        #expect(baked.makeUSDA().contains("NormalTexture.outputs:rgb"))

        // Directional check: sample exact UV positions corresponding to known slopes on the sinusoidal wave.
        // In this layout (+X right -> +u, +Y down -> -v), T = +X and B = -Y, so:
        //   normal = normalize(dzdx, dzdy, -1) => dot(normal, T) = +dzdx, dot(normal, B) = -dzdy.
        // For x near 0, y near 0: dzdx > 0 -> R > 128; for x = pi/(6*1) = 0.1667, y = 0: dzdx < 0 -> R < 128.
        func sampleNormalPixel(worldX: Float, worldY: Float, in textured: TexturedMesh) -> (r: Int, g: Int, b: Int) {
            let u0 = textured.uvs[0], u1 = textured.uvs[1], u3 = textured.uvs[5]
            let fx = worldX / extent, fy = worldY / extent
            let uv = u0 + (u1 - u0) * fx + (u3 - u0) * fy
            let px = min(max(Int((uv.x * Float(textured.textureWidth)).rounded()), 0), textured.textureWidth - 1)
            let py = min(max(Int(((1 - uv.y) * Float(textured.textureHeight)).rounded()), 0), textured.textureHeight - 1)
            let off = (py * textured.textureWidth + px) * 4
            let bytes = textured.normalRGBA!
            return (Int(bytes[off]), Int(bytes[off + 1]), Int(bytes[off + 2]))
        }
        // At (0.04, 0.04): cos(6π·0.04)>0, cos(6π·0.04)>0 -> dzdx > 0; sin>0, sin>0 -> dzdy < 0 -> -dzdy > 0.
        let posSlope = sampleNormalPixel(worldX: 0.04, worldY: 0.04, in: baked)
        #expect(posSlope.r > 140 && posSlope.g > 135 && posSlope.b > 200)
        // At (0.16, 0.04): cos(6π·0.16) ≈ -1 -> dzdx < 0.
        let negSlope = sampleNormalPixel(worldX: 0.16, worldY: 0.04, in: baked)
        #expect(negSlope.r < 115 && negSlope.b > 200)

        // Mirrored-chart handedness check (-X facing wall where dot(cross(N, T), rawB) < 0):
        // Wall at x = 0 facing -X, tilted slightly toward +Z (normal = normalize(-1, 0, +0.4)).
        var mirrorDense = Mesh()
        var mirrorCoarse = Mesh()
        let wallNormal = SIMD3<Float>(-1, 0, 0)
        let tiltedWallNormal = simd_normalize(SIMD3<Float>(-1, 0, 0.4))
        for gy in 0...8 {
            for gz in 0...8 {
                mirrorDense.positions.append(SIMD3(0, Float(gy) * 0.03, Float(gz) * 0.03))
                mirrorDense.normals.append(tiltedWallNormal)
                mirrorDense.colors.append(SIMD3(180, 180, 180))
            }
        }
        for gy in 0..<8 {
            for gz in 0..<8 {
                let a = UInt32(gy * 9 + gz), b = a + 1, c = a + 9, d = c + 1
                mirrorDense.indices.append(contentsOf: [a, c, d, a, d, b])
            }
        }
        let wallSpan: Float = 8 * 0.03
        mirrorCoarse.positions = [
            SIMD3(0, 0, 0), SIMD3(0, wallSpan, 0),
            SIMD3(0, wallSpan, wallSpan), SIMD3(0, 0, wallSpan),
        ]
        mirrorCoarse.normals = Array(repeating: wallNormal, count: 4)
        mirrorCoarse.colors = Array(repeating: SIMD3<UInt8>(180, 180, 180), count: 4)
        mirrorCoarse.indices = [0, 1, 2, 0, 2, 3]
        let mirrorBaked = try TextureAtlasBuilder.build(mesh: mirrorCoarse, denseMesh: mirrorDense, sampler: BestViewSampler(estimates: []), atlasSize: 64)
        let mirrorBytes = try #require(mirrorBaked.normalRGBA)
        // Project(-X chart) uses (z, y), so T = +Z -> dot(tiltedWallNormal, +Z) > 0 -> R > 155, G ≈ 128.
        let centerUV = (mirrorBaked.uvs[0] + mirrorBaked.uvs[2]) * 0.5
        let mpx = Int((centerUV.x * 64).rounded()), mpy = Int(((1 - centerUV.y) * 64).rounded())
        let mOff = (mpy * 64 + mpx) * 4
        #expect(mirrorBytes[mOff] > 155)
        #expect(abs(Int(mirrorBytes[mOff + 1]) - 128) <= 4)
        #expect(mirrorBytes[mOff + 2] > 200)

        let dir = FileManager.default.temporaryDirectory.appending(path: "lingbot-normal-usdz-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let usdzURL = dir.appending(path: "bumpy.usdz")
        try baked.writeUSDZ(to: usdzURL)
        #if os(macOS)
        let checker = URL(filePath: "/usr/bin/usdchecker")
        if FileManager.default.isExecutableFile(atPath: checker.path(percentEncoded: false)) {
            let process = Process()
            process.executableURL = checker
            process.arguments = ["--arkit", usdzURL.path(percentEncoded: false)]
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
            let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            process.waitUntilExit()
            #expect(process.terminationStatus == 0, "\(output)")
            #expect(output.contains("Success"), "\(output)")
        }
        #endif
    }
}

struct SceneMapperTests {
    /// A portrait iPhone 1920 × 1440 sensor image: the first view sits at the origin, level and facing +Z.
    @Test func firstViewAnchorsTheScene() {
        var mapper = SceneMapper()
        var camera = simd_float4x4(simd_quatf(angle: 0.7, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: -.pi / 2, axis: SIMD3(0, 0, 1)))
        camera.columns.3 = SIMD4(1, 1.4, -2, 1)
        let intrinsics = simd_float3x3(columns: (SIMD3(1500, 0, 0), SIMD3(0, 1500, 0), SIMD3(959.5, 719.5, 1)))
        let placement = mapper.place(cameraTransform: camera, intrinsics: intrinsics,
                                     imageSize: SIMD2(1920, 1440), rotationDegrees: 90)
        #expect(placement.orientation == .clockwise)
        #expect(simd_length(placement.transform.columns.3 - SIMD4(0, 0, 0, 1)) < 1e-4)
        // Image down is gravity, and the view looks along +Z.
        #expect(simd_length(placement.transform.columns.1 - SIMD4(0, 1, 0, 0)) < 1e-4)
        #expect(simd_length(placement.transform.columns.2 - SIMD4(0, 0, 1, 0)) < 1e-4)
        // 1440 px square crop scaled to 224 px: focal length 1500 · 224 / 1440.
        #expect(abs(placement.intrinsics.x - 1500 * 224 / 1440) < 1e-3)
        #expect(abs(placement.intrinsics.z - 111.5) < 1e-3)
    }

    @Test func laterViewsShareTheFirstViewsScene() {
        var mapper = SceneMapper()
        let intrinsics = simd_float3x3(diagonal: SIMD3(1500, 1500, 1))
        _ = mapper.place(cameraTransform: matrix_identity_float4x4, intrinsics: intrinsics, imageSize: SIMD2(1920, 1440), rotationDegrees: 0)
        var moved = matrix_identity_float4x4
        moved.columns.3 = SIMD4(0.5, 0, 0, 1)
        let second = mapper.place(cameraTransform: moved, intrinsics: intrinsics, imageSize: SIMD2(1920, 1440), rotationDegrees: 0)
        // ARKit's +X stays +X in the scene when the first view faces -Z.
        #expect(simd_length(second.transform.columns.3 - SIMD4(0.5, 0, 0, 1)) < 1e-4)
        mapper.reset()
        let restarted = mapper.place(cameraTransform: moved, intrinsics: intrinsics, imageSize: SIMD2(1920, 1440), rotationDegrees: 0)
        #expect(simd_length(restarted.transform.columns.3 - SIMD4(0, 0, 0, 1)) < 1e-4)
    }

    @Test func featurePreviewSharesSceneAnchorAndDeduplicates() {
        var mapper = SceneMapper()
        var camera = matrix_identity_float4x4
        camera.columns.3 = SIMD4(1, 2, 3, 1)
        #expect(mapper.scenePoint(from: SIMD3(1, 2, 1)) == nil)
        mapper.anchorIfNeeded(cameraTransform: camera, rotationDegrees: 0)
        // A point 2 m in front of the camera (-Z in ARKit) lands at +2 m along +Z in scene coordinates.
        let mapped = mapper.scenePoint(from: SIMD3(1, 2, 1))
        #expect(mapped != nil)
        #expect(simd_length(mapped! - SIMD3(0, 0, 2)) < 1e-4)

        var preview = FeaturePointPreview(voxelSize: 0.05, maxPoints: 200)
        // Too few points yields nil.
        preview.add((0..<50).map { SIMD3<Float>(Float($0) * 0.1, 0, 2) })
        #expect(preview.makePointCloud() == nil)
        // Add enough distinct voxels to build a cloud, plus duplicates inside existing voxels.
        preview.add((0..<120).map { SIMD3<Float>(Float($0) * 0.1, 0, 2) })
        preview.add((0..<120).map { SIMD3<Float>(Float($0) * 0.1 + 0.01, 0, 2) })
        let cloud = preview.makePointCloud()
        #expect(cloud != nil)
        #expect(cloud?.points.count == 120)
        // Unchanged preview returns nil until new points arrive.
        #expect(preview.makePointCloud() == nil)
        preview.reset()
        #expect(preview.count == 0)
    }
}

struct GroundTruthDepthTests {
    @Test func roundTripsAndSanitizesInvalidValues() throws {
        let view0: [Float] = [1.25, 0, .nan, -0.5]
        let view1: [Float] = [2.5, .infinity, 3.75, 0.4]
        let original = GroundTruthDepth(side: 2, depths: [view0, view1])
        #expect(original.hasValidDepth)

        let encoded = try original.data()
        #expect(encoded.starts(with: Data("LINGBOT-DEPTH 1\n".utf8)))

        let decoded = try GroundTruthDepth(data: encoded)
        #expect(decoded.side == 2)
        #expect(decoded.depths.count == 2)
        #expect(decoded.depths[0] == [1.25, 0, 0, 0])
        #expect(decoded.depths[1] == [2.5, 0, 3.75, 0.4])
    }

    @Test func rejectsCorruptOrTruncatedData() throws {
        let valid = try GroundTruthDepth(side: 2, depths: [[1, 2, 3, 4]]).data()
        #expect(throws: Error.self) {
            _ = try GroundTruthDepth(data: Data("WRONG-HEADER 1\n".utf8))
        }
        #expect(throws: Error.self) {
            _ = try GroundTruthDepth(data: valid.dropLast(4))
        }
        #expect(!GroundTruthDepth(side: 2, depths: [[0, 0, 0, 0]]).hasValidDepth)
    }
}

struct RectangularRecordingTests {
    @Test func scanPreservesDistinctPreviewAndDetailShapes() throws {
        let previewSize = FrameSize(width: 3, height: 4)
        let detailSize = FrameSize(width: 8, height: 6)
        func frame(_ size: FrameSize) -> ScanFrame {
            ScanFrame(id: 7, rgb: (0..<(size.pixelCount * 4)).map(UInt8.init), size: size,
                      transform: matrix_identity_float4x4, intrinsics: SIMD4(6, 8, 1, 2))
        }
        let preview = frame(previewSize), detail = frame(detailSize)
        let bytes = try ScanRecording(preview: [preview], detail: [detail]).data()
        #expect(bytes.starts(with: Data("LINGBOT-SCAN 2\n".utf8)))
        let recording = try ScanRecording(data: bytes)
        #expect(recording.preview.first?.id == 7)
        #expect(recording.preview.first?.size == previewSize)
        #expect(recording.detail.first?.size == detailSize)
        #expect(recording.preview.first?.rgb == preview.rgb)
        #expect(recording.detail.first?.rgb == detail.rgb)
        #expect(recording.detail.first?.intrinsics == detail.intrinsics)
        #expect(throws: ReconstructionError.invalidFrame) {
            _ = try ScanRecording(data: bytes.dropLast())
        }
    }

    @Test func depthPreservesRectangularRowsAndLegacyBytes() throws {
        let rectangular = GroundTruthDepth(size: FrameSize(width: 3, height: 2), depths: [[1, 2, 3, 4, 5, 6]])
        let encoded = try rectangular.data()
        #expect(encoded.starts(with: Data("LINGBOT-DEPTH 2\n".utf8)))
        #expect(try GroundTruthDepth(data: encoded) == rectangular)
        let legacy = Data("LINGBOT-DEPTH 1\n".utf8) + Data([1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 128, 63])
        let decoded = try GroundTruthDepth(data: legacy)
        #expect(decoded == GroundTruthDepth(side: 1, depths: [[1]]))
        #expect(try decoded.data() == legacy)
    }
}
