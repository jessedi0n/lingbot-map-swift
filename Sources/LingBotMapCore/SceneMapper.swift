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
        /// fx, fy, cx, cy of the upright square image at `ModelInput.previewSide`.
        /// `ScanFrame.resized(rgb:side:)` scales them to other sizes.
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
        cameraTransform: simd_float4x4, intrinsics: simd_float3x3, imageSize: SIMD2<Float>, rotationDegrees: Double
    ) -> Placement {
        // The model uses image axes: Y down, looking down +Z.
        let cameraToWorld = cameraTransform * simd_float4x4(diagonal: SIMD4(1, -1, -1, 1))
        let orientation = ImageOrientation(degrees: rotationDegrees)
        let upright = cameraToWorld * orientation.cameraToSensorAxes
        let worldToScene = self.worldToScene ?? SceneAxes.worldToScene(firstView: upright)
        self.worldToScene = worldToScene

        // Center-crop to a square and scale to the preview size.
        let side = min(imageSize.x, imageSize.y)
        let scale = side > 0 ? Float(ModelInput.previewSide) / side : 0
        let sensor = SIMD4(
            intrinsics.columns.0.x * scale, intrinsics.columns.1.y * scale,
            (intrinsics.columns.2.x - (imageSize.x - side) / 2 + 0.5) * scale - 0.5,
            (intrinsics.columns.2.y - (imageSize.y - side) / 2 + 0.5) * scale - 0.5
        )
        return Placement(
            transform: worldToScene * upright,
            intrinsics: orientation.intrinsics(sensor, side: ModelInput.previewSide),
            orientation: orientation
        )
    }
}
