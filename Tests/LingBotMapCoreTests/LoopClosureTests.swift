import Foundation
import Testing
import simd
@testable import LingBotMapCore

@Suite struct LoopClosureTests {
    @Test(arguments: [24, 120]) func poseGraphClosesDriftingCircle(count: Int) throws {
        let poses = (0..<count).map { index in
            let progress = Float(index) / Float(count - 1)
            let angle = 2 * Float.pi * progress
            let position = SIMD3(1.8 * cos(angle) + 0.08 * progress, 0, 1.8 * sin(angle))
            return Self.camera(position: position, yaw: angle + progress * 4 * .pi / 180)
        }
        let edge = PoseEdge(from: count - 1, to: 0, relativeTransform: matrix_identity_float4x4,
                            translationWeight: 25, rotationWeight: 25, isLoopClosure: true)
        let result = PoseGraphOptimizer.optimize(poses: poses, edges: [edge])
        let first = try #require(result.optimizedTransforms.first)
        let last = try #require(result.optimizedTransforms.last)
        #expect(first == poses[0])
        #expect(simd_distance(first.columns.3, last.columns.3) < 0.002)
        #expect(simd_distance(first.columns.2, last.columns.2) < 0.001)
        #expect(result.finalResidual < 0.05 * result.initialResidual)
        #expect(result.iterations > 0)

        for pose in result.optimizedTransforms {
            let rotation = Self.rotation(of: pose)
            let gram = rotation.transpose * rotation
            for column in 0..<3 {
                #expect(simd_distance(gram[column], matrix_identity_float3x3[column]) < 1e-6)
            }
            #expect(abs(simd_determinant(rotation) - 1) < 1e-6)
        }
    }

    @Test func registeredRoomRevisitReducesSurfaceDisagreement() async throws {
        // The first two windows start slowly, so both overlap the final view's revisit and can
        // confirm the drift independently of each other's depth.
        let path = (0..<24).map { index -> simd_float4x4 in
            let progress = index < 18 ? Float(index) * 19.25 / 17 : 19.25 + 0.75 * Float(index - 18)
            let angle = 2 * Float.pi * progress / 23
            return Self.camera(position: SIMD3(0.35 + 0.55 * cos(angle), 0, 0.55 * sin(angle)), yaw: 0.25, pitch: -0.10)
        }
        let fusion = try await Self.register(path, withDrift: true)
        let before = await fusion.views
        let first = try #require(before.first { $0.frame.id == 0 })
        let last = try #require(before.first { $0.frame.id == path.count - 1 })
        let disagreement = try #require(Self.disagreement(first, last))
        let report = await fusion.closeLoops()
        #expect(report.candidatesChecked > 0)
        let loop = try #require(report.acceptedLoops.first { $0.fromIndex == 0 && $0.toIndex == path.count - 1 })
        #expect(loop.inlierCount >= 120)
        #expect(loop.medianError <= 0.02)

        let graph = try #require(report.poseGraph)
        #expect(graph.finalResidual < graph.initialResidual)
        let after = await fusion.views
        let correctedFirst = try #require(after.first { $0.frame.id == 0 })
        let correctedLast = try #require(after.first { $0.frame.id == path.count - 1 })
        let correctedDisagreement = try #require(Self.disagreement(correctedFirst, correctedLast))
        #expect(correctedDisagreement < disagreement * 0.5,
                "Surface disagreement went from \(disagreement) m to \(correctedDisagreement) m")

        let cloud = try await fusion.refine()
        #expect(!cloud.points.isEmpty)
        let refined = await fusion.views
        let refinedFirst = try #require(refined.first { $0.frame.id == 0 })
        let refinedLast = try #require(refined.first { $0.frame.id == path.count - 1 })
        let refinedDisagreement = try #require(Self.disagreement(refinedFirst, refinedLast))
        #expect(refinedDisagreement < disagreement * 0.5)
    }

    @Test func nonLoopingTrajectoryKeepsTrackedPoses() async throws {
        let path = (0..<24).map {
            Self.camera(position: SIMD3(-1.3 + Float($0) * 0.10, 0, 0), yaw: 0.25, pitch: -0.10)
        }
        let fusion = try await Self.register(path, withDrift: true)
        let before = await fusion.views
        #expect(Set(before.map(\.frame.id)).count == path.count)
        let report = await fusion.closeLoops()
        #expect(report.acceptedLoops.isEmpty)
        #expect(report.poseGraph == nil)
        let after = await fusion.views
        #expect(after.map(\.frame.transform) == before.map(\.frame.transform))
    }

    @Test func texturedSinglePlaneFailsGeometricVerification() {
        let count = 11
        let imagePose = Self.camera(position: .zero, yaw: 0)
        let views = (0..<count).map { id -> DepthEstimate in
            let (frame, observation) = Self.render(id: id, truth: imagePose, tracked: imagePose, singlePlane: true)
            return DepthEstimate(image: MatchImage(frame), depth: observation, window: id,
                                 correction: DepthCorrection(side: frame.side, scale: 1), anchors: [], isAnchored: true)
        }
        let result = LoopClosureDetector.detect(in: views, config: LoopClosureConfig())
        #expect(result.checked == 1)
        #expect(result.loops.isEmpty)
    }

    @Test func shiftedRevisitStillReachesGeometricVerification() throws {
        // A ~9 deg yaw shift moves image features by ~1 cell on the 8x8 descriptor grid;
        // shift-tolerant matching keeps genuine revisits above minVisualSimilarity.
        let count = 12
        let basePose = Self.camera(position: SIMD3(0.35, 0, 0), yaw: 0.25, pitch: -0.10)
        let revisitPose = Self.camera(position: SIMD3(0.38, 0, 0.02), yaw: 0.25 + 9 * .pi / 180, pitch: -0.10)
        let views = (0..<count).map { id -> DepthEstimate in
            let pose = id == count - 1 ? revisitPose : (id == 0 ? basePose : Self.camera(position: SIMD3(2 + Float(id) * 0.2, 0, 0), yaw: 1.5))
            let (frame, observation) = Self.render(id: id, truth: pose, tracked: pose)
            return DepthEstimate(image: MatchImage(frame), depth: observation, window: id,
                                 correction: DepthCorrection(side: frame.side, scale: 1), anchors: [], isAnchored: true)
        }
        let result = LoopClosureDetector.detect(in: views, config: LoopClosureConfig())
        #expect(result.checked >= 1)
        #expect(result.loops.contains { $0.fromIndex == 0 && $0.toIndex == count - 1 })
    }

    @Test func depthScaleMismatchDoesNotBecomeCameraMotion() throws {
        // Zero drift: the revisit's tracked pose is exact, but its depth reads 8% deep. Rigid
        // alignment explains the mismatch as ~20 cm of camera motion away from the 2.6 m wall.
        let count = 12
        let pose = Self.camera(position: SIMD3(0.35, 0, 0), yaw: 0.25, pitch: -0.10)
        let views = (0..<count).map { id -> DepthEstimate in
            let truth = id == 0 || id == count - 1 ? pose : Self.camera(position: SIMD3(2 + Float(id) * 0.2, 0, 0), yaw: 1.5)
            return Self.estimate(id: id, truth: truth, depthScale: id == count - 1 ? 1.08 : 1)
        }
        // A loose correction bound, so only the depth-scale model keeps the fake motion out.
        let result = LoopClosureDetector.detect(in: views, config: LoopClosureConfig(maxTranslationCorrection: 0.5))
        let loop = try #require(result.loops.first { $0.fromIndex == 0 && $0.toIndex == count - 1 })
        #expect(abs(loop.depthScale * 1.08 - 1) < 0.01, "depth scale \(loop.depthScale)")
        let correction = RigidPose(loop.relativeTransform)
        #expect(simd_length(correction.translation) < 0.01, "fake camera shift \(simd_length(correction.translation)) m")
        #expect(simd_length(correction.rotationLog) * 180 / .pi < 0.3)
    }

    @Test func revisitNeedsConfirmationFromAnotherDepthWindow() throws {
        // Views 0 and 1 come from different network windows; views 12 and 13 share one.
        let poses = [
            Self.camera(position: SIMD3(0.35, 0, 0), yaw: 0.25, pitch: -0.10),
            Self.camera(position: SIMD3(0.40, 0, 0.03), yaw: 0.27, pitch: -0.10),
        ]
        let revisits = [
            Self.camera(position: SIMD3(0.37, 0, 0.01), yaw: 0.25, pitch: -0.10),
            Self.camera(position: SIMD3(0.36, 0, -0.02), yaw: 0.24, pitch: -0.10),
        ]
        func views(tiltingWindowZero tilt: Float) -> [DepthEstimate] {
            (0..<14).map { id in
                switch id {
                case 0, 1: Self.estimate(id: id, truth: poses[id], depthTilt: id == 0 ? tilt : 0)
                case 12, 13: Self.estimate(id: id, truth: revisits[id - 12], window: 12)
                default: Self.estimate(id: id, truth: Self.camera(position: SIMD3(2 + Float(id) * 0.2, 0, 0), yaw: 1.5))
                }
            }
        }
        let config = LoopClosureConfig()
        let consistent = views(tiltingWindowZero: 0)
        let agreed = try #require(LoopClosureDetector.detect(in: consistent, config: config).loops.first)
        #expect(LoopClosureDetector.isConfirmed(agreed, in: consistent, config: config))

        // One window's depth leans across the image, as monocular depth often does. Its loop still
        // verifies, but the other window measures a different correction, so cameras stay put.
        let tilted = views(tiltingWindowZero: 0.16)
        let loops = LoopClosureDetector.detect(in: tilted, config: config).loops
        let distorted = try #require(loops.first { $0.fromIndex == 0 })
        #expect(simd_length(RigidPose(distorted.relativeTransform).rotationLog) * 180 / .pi > 2.5)
        #expect(!LoopClosureDetector.isConfirmed(distorted, in: tilted, config: config))
    }

    /// One registered view of the synthetic room with exact tracking, optionally with depth that is
    /// scaled or that grows by `depthTilt` (as a fraction) from the left image edge to the right.
    private static func estimate(
        id: Int, truth: simd_float4x4, window: Int? = nil, depthScale: Float = 1, depthTilt: Float = 0
    ) -> DepthEstimate {
        let (frame, observation) = render(id: id, truth: truth, tracked: truth)
        let side = observation.side
        let depth = observation.depth.indices.map { pixel in
            observation.depth[pixel] * depthScale * (1 + depthTilt * (Float(pixel % side) / Float(side - 1) - 0.5))
        }
        let distorted = DepthObservation(
            rgb: observation.rgb, side: side, depth: depth, confidence: observation.confidence,
            translation: observation.translation, rotation: observation.rotation, fieldOfView: observation.fieldOfView
        )
        return DepthEstimate(image: MatchImage(frame), depth: distorted, window: window ?? id,
                             correction: DepthCorrection(side: side, scale: 1), anchors: [], isAnchored: true)
    }

    private static func rotation(of pose: simd_float4x4) -> simd_float3x3 {
        simd_float3x3((0..<3).map { SIMD3(pose[$0].x, pose[$0].y, pose[$0].z) })
    }

    private static func camera(position: SIMD3<Float>, yaw: Float, pitch: Float = 0) -> simd_float4x4 {
        let rotation = simd_quatf(angle: yaw, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: pitch, axis: SIMD3(1, 0, 0))
        var pose = simd_float4x4(rotation)
        pose.columns.3 = SIMD4(position, 1)
        return pose
    }

    private static func register(_ path: [simd_float4x4], withDrift: Bool) async throws -> ScanFusion {
        let frames = path.enumerated().map { id, truth in
            let t = withDrift ? Float(id) / Float(path.count - 1) : 0
            let drift = camera(position: SIMD3(0.08 * t, 0, 0), yaw: (4 * .pi / 180) * t)
            return render(id: id, truth: truth, tracked: drift * truth)
        }
        let fusion = ScanFusion()
        for start in stride(from: 0, to: frames.count, by: 3) {
            let window = frames[start..<(start + 3)]
            try await fusion.register(frames: window.map(\.0), depth: window.map(\.1))
        }
        return fusion
    }

    private static func render(
        id: Int, truth: simd_float4x4, tracked: simd_float4x4, singlePlane: Bool = false
    ) -> (ScanFrame, DepthObservation) {
        let side = ModelInput.previewSide
        let intrinsics = SIMD4<Float>(110, 110, 111.5, 111.5)
        let origin = truth.columns.3
        var rgba = [UInt8](repeating: 255, count: side * side * 4)
        var depth = [Float](repeating: 0, count: side * side)
        for pixel in depth.indices {
            let x = (Float(pixel % side) - intrinsics.z) / intrinsics.x
            let y = (Float(pixel / side) - intrinsics.w) / intrinsics.y
            let ray = truth * SIMD4(x, y, 1, 0)
            var hit = (2.6 - origin.z) / ray.z
            if !singlePlane {
                if ray.x > 0 { hit = min(hit, (1.7 - origin.x) / ray.x) }
                if ray.x < 0 { hit = min(hit, (-1.7 - origin.x) / ray.x) }
                if ray.y > 0 { hit = min(hit, (0.85 - origin.y) / ray.y) }
                if ray.y < 0 { hit = min(hit, (-1.15 - origin.y) / ray.y) }
            }
            depth[pixel] = hit
            let p = origin + hit * ray
            let low = sin(p.x * 5 + p.y * 3) * cos(p.z * 4 - p.y * 6)
            let high = sin(p.x * 32 + p.z * 21) * cos(p.y * 37 + p.z * 26)
            let value = UInt8(clamping: Int(127 + 65 * low + 35 * high))
            for channel in 0..<3 { rgba[pixel * 4 + channel] = value }
        }

        let frame = ScanFrame(id: id, rgb: rgba, transform: tracked, intrinsics: intrinsics)
        let observation = DepthObservation(
            rgb: rgba, side: side, depth: depth, confidence: [Float](repeating: 4, count: depth.count),
            translation: SIMD3(origin.x, origin.y, origin.z), rotation: simd_quatf(rotation(of: truth)),
            fieldOfView: SIMD2(repeating: .pi / 2)
        )
        return (frame, observation)
    }

    private static func disagreement(_ a: DepthEstimate, _ b: DepthEstimate) -> Float? {
        // The first and last synthetic true cameras coincide, so pixels correspond directly.
        median(stride(from: 0, to: a.size.pixelCount, by: 13).compactMap { pixel in
            guard let da = a.metricDepth(at: pixel), let db = b.metricDepth(at: pixel) else { return nil }
            return simd_distance(a.position(of: pixel, distance: da), b.position(of: pixel, distance: db))
        })
    }
}
