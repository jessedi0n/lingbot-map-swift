import simd

/// Scene axes anchored at the first view: X right, Y down along gravity, Z forward along the floor.
public enum SceneAxes {
    /// `view` maps an upright image camera (Y down, Z forward) to ARKit’s gravity-aligned, Y-up world.
    public static func worldToScene(firstView view: simd_float4x4) -> simd_float4x4 {
        func horizontal(_ axis: SIMD4<Float>) -> SIMD3<Float> { SIMD3(axis.x, 0, axis.z) }
        var forward = horizontal(view.columns.2)
        if simd_length(forward) < 0.35 {
            // Looking almost straight down or up. The image’s vertical axis gives the heading.
            forward = horizontal(view.columns.1) * (view.columns.2.y < 0 ? -1 : 1)
        }
        guard simd_length(forward) > 0.01 else { return view.inverse }
        forward = simd_normalize(forward)
        let down = SIMD3<Float>(0, -1, 0)
        let right = simd_cross(down, forward)
        return simd_float4x4(columns: (
            SIMD4(right, 0), SIMD4(down, 0), SIMD4(forward, 0), view.columns.3
        )).inverse
    }
}
