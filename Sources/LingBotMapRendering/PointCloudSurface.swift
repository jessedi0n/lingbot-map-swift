#if canImport(UIKit)
import LingBotMapCore
import MetalKit
import SwiftUI
import simd

struct PointCloudSurface: UIViewRepresentable {
    let cloud: PointCloud
    let mesh: Mesh?
    let texturedMesh: TexturedMesh?
    var splats: GaussianSplatCloud? = nil
    let orbit: SIMD2<Float>
    let zoom: Float

    func makeCoordinator() -> PointCloudRenderer {
        PointCloudRenderer()
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: context.coordinator.device)
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        view.clearDepth = 1
        view.isPaused = true
        view.enableSetNeedsDisplay = true
        view.delegate = context.coordinator
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        context.coordinator.update(cloud: cloud, mesh: mesh, texturedMesh: texturedMesh, splats: splats,
                                   orbit: orbit, zoom: zoom)
        view.setNeedsDisplay()
    }
}
#endif
