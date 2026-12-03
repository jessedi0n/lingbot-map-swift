#if canImport(UIKit)
import LingBotMapCore
import SwiftUI
import simd

/// Shows a scan with Metal: Gaussian splats or the mesh when given, otherwise the point cloud.
/// Drag to orbit and pinch to zoom. Available on iOS. The module is empty on macOS.
public struct PointCloudViewer: View {
    let cloud: PointCloud
    let mesh: Mesh?
    let texturedMesh: TexturedMesh?
    let splats: GaussianSplatCloud?

    /// The view is framed by `cloud`, so switching between the cloud, `mesh`, and `splats` keeps the camera.
    /// Non-empty `splats` take precedence over the meshes.
    public init(cloud: PointCloud, mesh: Mesh? = nil, texturedMesh: TexturedMesh? = nil, splats: GaussianSplatCloud? = nil) {
        self.cloud = cloud
        self.mesh = mesh
        self.texturedMesh = texturedMesh
        self.splats = splats
    }

    /// Starts slightly above the scene.
    @State private var orbit = SIMD2<Float>(0, 0.2)
    @State private var zoom: Float = 1
    @GestureState private var drag = CGSize.zero
    @GestureState private var pinch: CGFloat = 1

    public var body: some View {
        PointCloudSurface(
            cloud: cloud,
            mesh: mesh,
            texturedMesh: texturedMesh,
            splats: activeSplats,
            orbit: bounded(orbit + SIMD2(Float(drag.width), Float(drag.height)) / 160),
            zoom: viewZoom
        )
        .gesture(
            DragGesture()
                .updating($drag) { value, state, _ in state = value.translation }
                .onEnded { value in
                    orbit = bounded(orbit + SIMD2(Float(value.translation.width), Float(value.translation.height)) / 160)
                }
        )
        .simultaneousGesture(
            MagnifyGesture()
                .updating($pinch) { value, state, _ in state = value.magnification }
                .onEnded { value in zoom = boundedZoom(zoom * Float(value.magnification)) }
        )
        .accessibilityLabel(accessibilityLabel)
        .accessibilityValue(accessibilityValue)
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment: zoom = boundedZoom(zoom * 1.2)
            case .decrement: zoom = boundedZoom(zoom / 1.2)
            @unknown default: break
            }
        }
    }

    private var activeMesh: Mesh? {
        if let m = texturedMesh?.mesh, !m.indices.isEmpty { return m }
        return mesh.flatMap { $0.indices.isEmpty ? nil : $0 }
    }

    private var activeSplats: GaussianSplatCloud? {
        splats.flatMap { $0.isEmpty ? nil : $0 }
    }

    private var accessibilityLabel: Text {
        if activeSplats != nil { return Text("Reconstructed 3D Gaussian splats") }
        return activeMesh == nil ? Text("Reconstructed 3D point cloud") : Text("Reconstructed 3D surface")
    }

    private var accessibilityValue: Text {
        if let activeSplats { return Text("\(activeSplats.count.formatted()) splats") }
        return activeMesh.map { Text("\($0.triangleCount.formatted()) triangles") } ?? Text("\(cloud.points.count.formatted()) points")
    }

    private var viewZoom: Float {
        boundedZoom(zoom * Float(pinch))
    }

    /// Stops at the top and bottom so the scene can’t turn upside down.
    private func bounded(_ orbit: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2(orbit.x, min(max(orbit.y, -.pi / 2), .pi / 2))
    }

    private func boundedZoom(_ value: Float) -> Float {
        min(max(value, 0.4), 4.0)
    }
}
#endif
