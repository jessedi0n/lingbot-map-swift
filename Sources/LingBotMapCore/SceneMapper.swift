import simd

/// Places tracked camera frames, for example from ARKit, into the scene the model and fusion use.
///
/// The scene is anchored at the first mapped view: X right, Y down along gravity,
/// and Z forward along that view's heading. Call `reset()` when tracking restarts.
public struct SceneMapper: Sendable {
    /// Where a camera frame lands in the scene, and how to prepare its pixels.
    public struct Placement: Sendable {
        /// Camera to scene, for the upright image with X right, Y down, and Z forward.
        public let transform: simd_float4x4
        /// fx, fy, cx, cy of the upright image at the requested input size.
        public let intrinsics: SIMD4<Float>
        /// Pass this to `FrameSampler.sample(_:orientation:side:)`.
        public let orientation: ImageOrientation
    }

    private var worldToScene: simd_float4x4?

    public init() {}

    public mutating func reset() {
        worldToScene = nil
    }

    /// Anchors the scene frame on the first tracked camera pose if not already anchored.
    public mutating func anchorIfNeeded(cameraTransform: simd_float4x4, rotationDegrees: Double) {
        guard worldToScene == nil else { return }
        let cameraToWorld = cameraTransform * simd_float4x4(diagonal: SIMD4(1, -1, -1, 1))
        let orientation = ImageOrientation(degrees: rotationDegrees)
        let upright = cameraToWorld * orientation.cameraToSensorAxes
        worldToScene = SceneAxes.worldToScene(firstView: upright)
    }

    /// Transforms a world-space point (for example an ARKit feature point) into scene coordinates.
    /// Returns `nil` until the scene has been anchored.
    public func scenePoint(from worldPoint: SIMD3<Float>) -> SIMD3<Float>? {
        guard let worldToScene else { return nil }
        let transformed = worldToScene * SIMD4(worldPoint, 1)
        return SIMD3(transformed.x, transformed.y, transformed.z)
    }

    /// - Parameters:
    ///   - cameraTransform: Camera to world with Y up, looking down -Z, as in `ARCamera.transform`.
    ///   - intrinsics: The camera matrix in sensor pixels, as in `ARCamera.intrinsics`.
    ///   - imageSize: Width and height of the sensor image in pixels.
    ///   - rotationDegrees: The clockwise rotation that shows the sensor image upright,
    ///     such as `ARSession.viewRotationAngle`. It is 90 for a portrait iPhone.
    public mutating func place(
        cameraTransform: simd_float4x4, intrinsics: simd_float3x3, imageSize: SIMD2<Float>, rotationDegrees: Double,
        size: FrameSize = ModelInput.previewSize
    ) -> Placement {
        // The model uses image axes: Y down, looking down +Z.
        let cameraToWorld = cameraTransform * simd_float4x4(diagonal: SIMD4(1, -1, -1, 1))
        let orientation = ImageOrientation(degrees: rotationDegrees)
        let upright = cameraToWorld * orientation.cameraToSensorAxes
        let worldToScene = self.worldToScene ?? SceneAxes.worldToScene(firstView: upright)
        self.worldToScene = worldToScene

        let sensorSize = orientation.oriented(size)
        let sensor = sensorSize.croppingIntrinsics(
            SIMD4(intrinsics.columns.0.x, intrinsics.columns.1.y, intrinsics.columns.2.x, intrinsics.columns.2.y),
            from: imageSize
        )
        return Placement(
            transform: worldToScene * upright,
            intrinsics: orientation.intrinsics(sensor, imageSize: SIMD2(Float(sensorSize.width), Float(sensorSize.height))),
            orientation: orientation
        )
    }
}
