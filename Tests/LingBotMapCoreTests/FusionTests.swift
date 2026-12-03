import Foundation
import Testing
import simd
@testable import LingBotMapCore

/// Runs registration and fusion on synthetic room corners with known geometry.
@Suite struct FusionTests {
    /// A room corner: a back wall and, if present, a wall on the right.
    private struct Scene: Sendable {
        var back: Float = 2.5
        var right: Float = 1.3
        var texture: @Sendable (SIMD3<Float>) -> Bool = { _ in true }

        func distance(to point: SIMD3<Float>) -> Float {
            min(simd_length(SIMD2(max(point.x - right, 0), point.z - back)),
                simd_length(SIMD2(point.x - right, max(point.z - back, 0))))
        }
    }

    /// Distortion applied to one window: prediction = (true depth − shift) / scale.
    private struct Distortion: Sendable {
        var scale: Float = 1
        var shift: Float = 0
        var tilt: Float = 0
        /// Predicted camera translations, relative to the predicted depth.
        var translation: Float = 1
        var garbage = false
    }

    private struct Report {
        var rejected = 0
        var points = 0
        var offSurface: Float = 1
        var bias: Float = 1
        var projection: Float = .infinity
        var coverage: Float = 0

        var summary: String {
            String(format: "%d points, %.1f%% off surface, bias %+.1f%%, reprojection %.2f px, coverage %.0f%%, %d rejected",
                   points, offSurface * 100, bias * 100, projection, coverage * 100, rejected)
        }

        func isAccurate(coverage minimum: Float) -> Bool {
            offSurface < 0.02 && abs(bias) < 0.015 && projection < 0.5 && coverage >= minimum
        }
    }

    private static let cameras = (0..<9).map { camera(x: -0.5 + 0.11 * Float($0), yaw: -0.05 + 0.02 * Float($0)) }
    private static let drift = [
        Distortion(), Distortion(scale: 0.55, shift: 0.2, translation: 2),
        Distortion(scale: 1.8, translation: 0.6), Distortion(scale: 1.2, shift: -0.15, tilt: 0.06, translation: 1.4)
    ]
    /// A wall without image detail to triangulate.
    private static let plain = Scene(back: 2, right: 9, texture: { _ in false })

    @Test func scaleShiftAndTiltDriftOutOfOrder() async {
        let report = await Self.scan(Scene(), Self.cameras, windows: [0, 4, 2, 6], Self.drift)
        #expect(report.isAccurate(coverage: 0.9), "\(report.summary)")
    }

    @Test(arguments: [FrameSize(width: 224, height: 168), FrameSize(width: 168, height: 224)])
    func rectangularRoomPreservesMetricGeometry(_ size: FrameSize) async {
        let report = await Self.scan(Scene(), Self.cameras, windows: [0, 4, 2, 6], Self.drift, size: size)
        #expect(report.isAccurate(coverage: 0.9), "\(size): \(report.summary)")
    }

    @Test func poseJitter() async {
        let report = await Self.scan(Scene(), Self.cameras, windows: [0, 2, 4, 6], Self.drift, poseNoise: 0.003)
        #expect(report.offSurface < 0.08 && abs(report.bias) < 0.025 && report.coverage >= 0.85, "\(report.summary)")
    }

    @Test func plainWallRepeatedAtAnotherDepth() async {
        let report = await Self.scan(Self.plain, Self.cameras, windows: [0, 4, 2], [
            Distortion(), Distortion(scale: 1 / 1.2, translation: 1 / 1.2), Distortion(scale: 1 / 1.2, translation: 1 / 1.2)
        ])
        #expect(report.isAccurate(coverage: 0.9), "\(report.summary)")
    }

    /// The first window's scale is wrong by 30% until detail comes into view.
    @Test func plainStartRecoversMetricScale() async {
        let half = Scene(back: 2.2, right: 9, texture: { $0.x > 0.55 })
        let report = await Self.scan(half, Self.cameras, windows: [0, 4, 6], [
            Distortion(translation: 1 / 1.3), Distortion(scale: 0.8), Distortion(scale: 1.5)
        ])
        #expect(report.isAccurate(coverage: 0.85), "\(report.summary)")
    }

    @Test func failedDepthWindowAddsNoSurfaces() async {
        var bad = Self.drift
        bad[2] = Distortion(garbage: true)
        let report = await Self.scan(Scene(), Self.cameras, windows: [0, 4, 2, 6], bad)
        #expect(report.isAccurate(coverage: 0.9) && report.rejected == 1, "\(report.summary)")
    }

    /// The second half faces the other way, so it shares nothing with the first.
    @Test func newAreaWithoutOverlapIsKept() async {
        let apart = Self.cameras[..<3] + [0, 1, 2, 3, 4].map { Self.camera(x: -1 + 0.11 * Float($0), yaw: $0 < 1 ? -0.05 : 1.2) }
        let report = await Self.scan(Scene(), Array(apart), windows: [0, 4], [
            Distortion(scale: 1.4), Distortion(scale: 0.6, translation: 3)
        ])
        #expect(report.isAccurate(coverage: 0.85) && report.rejected == 0, "\(report.summary)")
    }

    @Test func inconsistentPlainWindowIsRejected() async {
        let report = await Self.scan(Self.plain, Self.cameras, windows: [0], [Distortion()], translations: [1, 4, 0.4])
        #expect(report.rejected == 1 && report.points == 0, "\(report.summary)")
    }

    @Test func rejectedWindowRecoversThroughOverlap() async {
        let report = await Self.scan(Self.plain, Self.cameras, windows: [0, 2], [Distortion(), Distortion()], translations: [1, 4, 0.4])
        #expect(report.isAccurate(coverage: 0.9) && report.rejected == 1, "\(report.summary)")
    }

    /// Exercises the local-alignment path (`views.count > 24`) across a long multi-window scan.
    @Test func longScanStaysAccurate() async {
        let count = 36
        let cameras = (0..<count).map { index in
            let t = Float(index) / Float(count - 1)
            return Self.camera(x: -1.4 + 2.4 * t, yaw: -0.06 + 0.12 * t)
        }
        let windows = stride(from: 0, to: count - 2, by: 2).map { $0 }
        let distortions = windows.enumerated().map { index, _ in
            Distortion(scale: 0.7 + 0.25 * Float(index % 4), shift: index.isMultiple(of: 3) ? 0.1 : -0.05)
        }
        let report = await Self.scan(Scene(back: 2.6, right: 2.2), cameras, windows: windows, distortions)
        #expect(report.isAccurate(coverage: 0.9) && report.rejected == 0, "\(report.summary)")
    }

    // MARK: - Live preview

    /// A deferred window joins the live preview as soon as an overlapping window registers,
    /// without waiting for `refine()`.
    @Test func deferredWindowJoinsLivePreview() async throws {
        let rendering = Self.render(Self.plain, Self.cameras)
        let fusion = ScanFusion()
        let first = [0, 1, 2], second = [2, 3, 4]
        await #expect(throws: ReconstructionError.self) {
            try await fusion.add(frames: first.map { rendering.frames[$0] },
                                 depth: rendering.observations(first, Distortion(), translations: [1, 4, 0.4]))
        }
        #expect(await fusion.deferredCount == 1)
        _ = try await fusion.add(frames: second.map { rendering.frames[$0] }, depth: rendering.observations(second, Distortion()))
        #expect(await fusion.deferredCount == 0)
        #expect(await fusion.mappedFrameIDs == Set(0...4))
        let mesh = try await fusion.liveMesh()
        let seen = Self.cells(of: mesh, on: Self.plain)
        let truth = rendering.cells[0].union(rendering.cells[1])
        #expect(Self.share(of: truth, near: seen) > 0.9)
    }

    /// The first window waits for the models while twelve windows' worth of views arrive. The
    /// preview used to take the newest window then and leave the older ones waiting until the
    /// scan stopped, so part of this sweep never appeared while scanning.
    @Test func livePreviewFallingBehindCoversTheSweep() async throws {
        // Turning right while walking: 4 cm and 4° between views, from the back wall to the right wall.
        let cameras = (0..<40).map { index in
            Self.camera(x: -0.6 + 0.04 * Float(index), yaw: -0.8 + 0.07 * Float(index))
        }
        let scene = Scene(back: 2.4, right: 1.6)
        let rendering = Self.render(scene, cameras)
        let schedule = Self.liveSchedule(FrameWindows(), rendering.frames, startup: 24, perWindow: 2)
        let windows = schedule.map(\.window)
        // Windows skip at most two views, and the preview catches up with the camera.
        for (previous, window) in zip(windows, windows.dropFirst()) {
            #expect(window[0] - previous[2] - 1 <= FrameWindows.defaultMaximumLiveGap)
        }
        #expect(cameras.count - 1 - (windows.last?.last ?? 0) <= FrameWindows.defaultMaximumLiveGap)

        let live = try await Self.livePreview(rendering, schedule, on: scene)
        #expect(live.coverage >= 0.9 && live.offSurface < 0.02,
                "coverage \(live.coverage), off surface \(live.offSurface)")

        // The same capture with the previous scheduling misses the start of the sweep.
        let before = Self.liveSchedule(NewestFirstWindows(), rendering.frames, startup: 24, perWindow: 2)
        let previous = try await Self.livePreview(rendering, before, on: scene, sharesImages: false)
        #expect(previous.coverage < live.coverage - 0.1, "before \(previous.coverage), after \(live.coverage)")
    }

    /// The windows a live preview processes, with how many views had arrived when each started.
    /// The first window takes `startup` views' time, later ones `perWindow`.
    private static func liveSchedule(
        _ scheduler: some LiveScheduler, _ frames: [ScanFrame], startup: Int, perWindow: Int
    ) -> [(window: [Int], arrived: Int)] {
        var scheduler = scheduler
        var schedule: [(window: [Int], arrived: Int)] = []
        var busyUntil = 0
        for (index, frame) in frames.enumerated() {
            scheduler.append(frame)
            let arrived = index + 1
            guard arrived >= busyUntil, let window = scheduler.nextLiveWindow() else { continue }
            schedule.append((window.map(\.id), arrived))
            busyUntil = arrived + (schedule.count == 1 ? startup : perWindow)
        }
        return schedule
    }

    /// Runs the schedule through fusion and compares the live mesh with the surface seen by
    /// every view up to the newest one the preview reached.
    private static func livePreview(
        _ rendering: Rendering, _ schedule: [(window: [Int], arrived: Int)], on scene: Scene, sharesImages: Bool = true
    ) async throws -> (coverage: Float, offSurface: Float) {
        let fusion = ScanFusion()
        var shared = 0
        for (index, (window, arrived)) in schedule.enumerated() {
            while sharesImages, shared < arrived {
                await fusion.addImage(rendering.frames[shared])
                shared += 1
            }
            let distortion = Distortion(scale: 0.7 + 0.25 * Float(index % 4), shift: index.isMultiple(of: 3) ? 0.1 : -0.05)
            _ = try? await fusion.add(frames: window.map { rendering.frames[$0] }, depth: rendering.observations(window, distortion))
        }
        let mesh = try await fusion.liveMesh()
        let newest = schedule.flatMap(\.window).max() ?? 0
        let truth = rendering.cells[0...newest].reduce(into: Set<SIMD3<Int32>>()) { $0.formUnion($1) }
        let off = mesh.positions.count { scene.distance(to: $0) > 0.05 }
        return (share(of: truth, near: cells(of: mesh, on: scene)), Float(off) / Float(max(mesh.positions.count, 1)))
    }

    /// Cells of the mesh vertices that lie on the scene's surfaces.
    private static func cells(of mesh: Mesh, on scene: Scene) -> Set<SIMD3<Int32>> {
        Set(mesh.positions.filter { scene.distance(to: $0) <= 0.05 }.map(cell))
    }

    /// The share of `truth` cells with a `covered` cell next to them.
    private static func share(of truth: Set<SIMD3<Int32>>, near covered: Set<SIMD3<Int32>>) -> Float {
        let near = truth.count { target in
            (-1...1).contains { x in
                (-1...1).contains { y in
                    (-1...1).contains { z in covered.contains(target &+ SIMD3(Int32(x), Int32(y), Int32(z))) }
                }
            }
        }
        return Float(near) / Float(max(truth.count, 1))
    }

    private static func camera(x: Float, yaw: Float) -> simd_float4x4 {
        var transform = simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)))
        transform.columns.3 = SIMD4(x, 0, 0, 1)
        return transform
    }

    /// Synthetic camera images and true depth, with the surface cells each view sees.
    private struct Rendering {
        var frames: [ScanFrame] = []
        var depths: [[Float]] = []
        var cells: [Set<SIMD3<Int32>>] = []

        /// The model output for one window, distorted as given.
        func observations(_ window: [Int], _ distortion: Distortion, translations: [Float]? = nil) -> [DepthObservation] {
            window.enumerated().map { offset, id in
                let frame = frames[id]
                let size = frame.size
                let width = size.width
                let depth = depths[id].enumerated().map { pixel, value -> Float in
                    if distortion.garbage {
                        // Arbitrary steps that no scale or shift can explain.
                        return 0.5 + 2.5 * Float((pixel % width / 37 * 5 + pixel / width / 41 * 3 + offset) % 7) / 7
                    }
                    let tilt = 1 + distortion.tilt * (Float(pixel % width) / (Float(width) / 2) - 1)
                    return (value - distortion.shift) / distortion.scale * tilt
                }
                let factor = translations?[offset] ?? 1
                return DepthObservation(
                    rgb: frame.rgb, size: size, depth: depth, confidence: [Float](repeating: 3, count: size.pixelCount),
                    translation: frame.position * factor * distortion.translation / distortion.scale,
                    rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), fieldOfView: SIMD2(1, 1)
                )
            }
        }
    }

    private static func render(
        _ scene: Scene, _ cameras: [simd_float4x4], poseNoise: Float = 0, size: FrameSize = ModelInput.previewSize
    ) -> Rendering {
        let width = size.width
        let cx = Float(width - 1) / 2, cy = Float(size.height - 1) / 2
        var seed: UInt64 = 11
        func noise() -> Float {
            seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(seed >> 40) / Float(1 << 23) - 1
        }
        var rendering = Rendering()
        for (id, camera) in cameras.enumerated() {
            var rgb = [UInt8](repeating: 255, count: size.pixelCount * 4)
            var depth = [Float](repeating: 0, count: size.pixelCount)
            var cells: Set<SIMD3<Int32>> = []
            for pixel in depth.indices {
                let ray = camera * SIMD4((Float(pixel % width) - cx) / 210, (Float(pixel / width) - cy) / 210, 1, 0)
                let origin = camera.columns.3
                var distance = ray.z > 0 ? (scene.back - origin.z) / ray.z : .infinity
                if ray.x > 0 { distance = min(distance, (scene.right - origin.x) / ray.x) }
                let point = origin + ray * distance
                depth[pixel] = distance
                var value: Float = 128
                let world = SIMD3(point.x, point.y, point.z)
                if scene.texture(world) {
                    value = 40 + 110 * texture(world * 22) + 70 * texture(world * 47)
                }
                for channel in 0..<3 { rgb[pixel * 4 + channel] = UInt8(clamping: Int(value + noise() * 1.5)) }
                cells.insert(cell(world))
            }
            rendering.depths.append(depth)
            rendering.cells.append(cells)
            var tracked = camera
            if poseNoise > 0 {
                tracked = camera * simd_float4x4(simd_quatf(ix: noise() * poseNoise / 3, iy: noise() * poseNoise / 3, iz: 0, r: 1).normalized)
                tracked.columns.3 = camera.columns.3 + SIMD4(noise(), noise(), noise(), 0) * poseNoise
            }
            rendering.frames.append(ScanFrame(id: id, rgb: rgb, size: size, transform: tracked, intrinsics: SIMD4<Float>(210, 210, cx, cy)))
        }
        return rendering
    }

    private static func scan(
        _ scene: Scene, _ cameras: [simd_float4x4], windows: [Int], _ distortions: [Distortion],
        poseNoise: Float = 0, translations: [Float]? = nil, size: FrameSize = ModelInput.previewSize
    ) async -> Report {
        let rendering = render(scene, cameras, poseNoise: poseNoise, size: size)
        let truth = windows.reduce(into: Set<SIMD3<Int32>>()) { truth, start in
            for id in start..<(start + 3) { truth.formUnion(rendering.cells[id]) }
        }
        let fusion = ScanFusion()
        var report = Report()
        for (index, (start, distortion)) in zip(windows, distortions).enumerated() {
            let window = Array(start..<(start + 3))
            let observations = rendering.observations(window, distortion, translations: index == 0 ? translations : nil)
            do {
                _ = try await fusion.add(frames: window.map { rendering.frames[$0] }, depth: observations)
            } catch {
                report.rejected += 1
            }
        }
        guard let cloud = try? await fusion.refine() else { return report }
        report.points = cloud.points.count
        var covered: Set<SIMD3<Int32>> = []
        var relative: [Float] = [], pixels: [Float] = []
        var off = 0
        for point in cloud.points {
            let error = scene.distance(to: point.position)
            if error > 0.05 { off += 1 } else { covered.insert(cell(point.position)) }
            // Compare along the ray from a camera that sees the point.
            for camera in [cameras[0], cameras[cameras.count - 1]] {
                let local = camera.inverse * SIMD4(point.position, 1)
                guard local.z > 0.2, abs(local.x / local.z) < 0.5, abs(local.y / local.z) < 0.5 else { continue }
                let origin = camera.columns.3
                let ray = SIMD4(point.position, 1) - origin
                var reach = ray.z > 0 ? (scene.back - origin.z) / ray.z : .infinity
                if ray.x > 0 { reach = min(reach, (scene.right - origin.x) / ray.x) }
                relative.append(1 / reach - 1)
                // How far the error moves the point in a view one scan step away.
                pixels.append(abs(1 / local.z - 1 / (local.z * reach)) * 0.11 * 210)
                break
            }
        }
        relative.sort()
        pixels.sort()
        if !relative.isEmpty {
            report.bias = relative[relative.count / 2]
            report.projection = pixels[pixels.count * 9 / 10]
        }
        report.offSurface = Float(off) / Float(max(cloud.points.count, 1))
        // A neighboring cell counts, since noise moves points across cell borders.
        let near = truth.count { target in
            (-1...1).contains { x in
                (-1...1).contains { y in
                    (-1...1).contains { z in covered.contains(target &+ SIMD3(Int32(x), Int32(y), Int32(z))) }
                }
            }
        }
        report.coverage = Float(near) / Float(max(truth.count, 1))
        return report
    }

    private static func cell(_ point: SIMD3<Float>) -> SIMD3<Int32> {
        SIMD3(Int32(floor(point.x / 0.05)), Int32(floor(point.y / 0.05)), Int32(floor(point.z / 0.05)))
    }

    /// Smooth value noise in 3D.
    private static func texture(_ point: SIMD3<Float>) -> Float {
        let base = floor(point)
        let t = point - base
        let blend = t * t * (SIMD3(repeating: 3) - 2 * t)
        func hash(_ x: Int, _ y: Int, _ z: Int) -> Float {
            var value = UInt32(truncatingIfNeeded: (Int(base.x) + x) &* 374_761_393 &+ (Int(base.y) + y) &* 668_265_263 &+ (Int(base.z) + z) &* 1_274_126_177)
            value = (value ^ (value >> 13)) &* 1_274_126_177
            return Float((value ^ (value >> 16)) & 0xFFFF) / 65_535
        }
        var result: Float = 0
        for corner in 0..<8 {
            let x = corner & 1, y = corner >> 1 & 1, z = corner >> 2
            let weight = (x == 1 ? blend.x : 1 - blend.x) * (y == 1 ? blend.y : 1 - blend.y) * (z == 1 ? blend.z : 1 - blend.z)
            result += weight * hash(x, y, z)
        }
        return result
    }
}

/// Picks the next window of a live preview.
private protocol LiveScheduler {
    mutating func append(_ frame: ScanFrame)
    mutating func nextLiveWindow() -> [ScanFrame]?
}

extension FrameWindows: LiveScheduler {
    fileprivate mutating func nextLiveWindow() -> [ScanFrame]? { next(finishing: false) }
}

/// The live scheduling before 2026-12-02: the newest complete window of neighboring views first.
private struct NewestFirstWindows: LiveScheduler {
    private var pending: [[ScanFrame]] = []
    private var tail: [ScanFrame] = []

    mutating func append(_ frame: ScanFrame) {
        tail.append(frame)
        if tail.count == ModelInput.framesPerWindow {
            pending.append(tail)
            tail = [frame]
        }
    }

    mutating func nextLiveWindow() -> [ScanFrame]? { pending.popLast() }
}
