#if canImport(UIKit)
import LingBotMapCore
import MetalKit
import OSLog
import simd

/// Draws a point cloud, a shaded mesh, or Gaussian splats when given, framed by the point cloud's bounds.
@MainActor
final class PointCloudRenderer: NSObject, MTKViewDelegate {
    private struct PointVertex {
        let position: SIMD4<Float>
        let color: SIMD4<Float>
    }

    private struct MeshVertex {
        let position: SIMD4<Float>
        let normal: SIMD4<Float>
        let color: SIMD4<Float>
    }

    private struct TexturedVertex {
        let position: SIMD4<Float>
        let normal: SIMD4<Float>
        let tangent: SIMD4<Float>
        let uv: SIMD2<Float>
        let pad: SIMD2<Float> = .zero
    }

    private struct SplatVertex {
        /// xyz in normalized scene units, w = opacity.
        let position: SIMD4<Float>
        let color: SIMD4<Float>
        /// Covariance in normalized scene units: xx, xy, xz, yy and yz, zz.
        let covarianceA: SIMD4<Float>
        let covarianceB: SIMD4<Float>
    }

    private struct SplatUniforms {
        let projection: simd_float4x4
        let viewport: SIMD2<Float>
    }

    private struct PointUniforms {
        let projection: simd_float4x4
        let pointSize: Float
    }

    private struct MeshUniforms {
        let projection: simd_float4x4
        let rotation: simd_float4x4
    }

    let device = MTLCreateSystemDefaultDevice()
    private let logger = Logger(subsystem: "LingBotMap", category: "rendering")
    private var queue: MTLCommandQueue?
    private var pointPipeline: MTLRenderPipelineState?
    private var meshPipeline: MTLRenderPipelineState?
    private var texturedPipeline: MTLRenderPipelineState?
    private var splatPipeline: MTLRenderPipelineState?
    private var depth: MTLDepthStencilState?
    /// Splats blend in sorted order, so they neither test nor write depth.
    private var splatDepth: MTLDepthStencilState?

    private struct ContentKey: Equatable {
        let cloud: UUID
        let mesh: UUID?
        let texturedMesh: UUID?
        let splats: UUID?
    }

    private var points: MTLBuffer?
    private var pointCount = 0
    private var meshVertices: MTLBuffer?
    private var meshIndices: MTLBuffer?
    private var indexCount = 0
    private var texturedVertices: MTLBuffer?
    private var texturedVertexCount = 0
    private var atlasTexture: MTLTexture?
    private var normalTexture: MTLTexture?
    private var fallbackNormalTexture: MTLTexture?
    private var splatVertices: MTLBuffer?
    private var sortKeys: [Float] = []
    private var sortBuckets: [UInt16] = []
    private var sortStarts = [Int](repeating: 0, count: (1 << 16) + 1)
    private var sortOrder: [UInt32] = []
    /// Splat centers in normalized scene units, for depth sorting.
    private var splatCenters: [SIMD3<Float>] = []
    /// Splat indices from back to front for `sortedDirection`.
    private var splatOrder: MTLBuffer?
    private var sortedDirection: SIMD3<Float>?
    private var contentKey: ContentKey?
    private var orbit = SIMD2<Float>.zero
    private var zoom: Float = 1

    override init() {
        super.init()
        guard let device else { return }
        do {
            let library = try device.makeLibrary(source: pointCloudShaders, options: nil)
            pointPipeline = try makePipeline(device, library, vertex: "cloud_vertex", fragment: "cloud_fragment", blending: true)
            meshPipeline = try makePipeline(device, library, vertex: "mesh_vertex", fragment: "mesh_fragment", blending: false)
            texturedPipeline = try makePipeline(device, library, vertex: "textured_vertex", fragment: "textured_fragment", blending: false)
            splatPipeline = try makePipeline(device, library, vertex: "splat_vertex", fragment: "splat_fragment", blending: true, premultiplied: true)
        } catch {
            logger.error("Renderer setup failed: \(error, privacy: .public)")
        }
        queue = device.makeCommandQueue()
        let descriptor = MTLDepthStencilDescriptor()
        descriptor.depthCompareFunction = .lessEqual
        descriptor.isDepthWriteEnabled = true
        depth = device.makeDepthStencilState(descriptor: descriptor)
        let splatDescriptor = MTLDepthStencilDescriptor()
        splatDescriptor.depthCompareFunction = .always
        splatDescriptor.isDepthWriteEnabled = false
        splatDepth = device.makeDepthStencilState(descriptor: splatDescriptor)
    }

    private func makePipeline(
        _ device: any MTLDevice, _ library: any MTLLibrary, vertex: String, fragment: String, blending: Bool,
        premultiplied: Bool = false
    ) throws -> MTLRenderPipelineState {
        let format = MTLRenderPipelineDescriptor()
        format.vertexFunction = library.makeFunction(name: vertex)
        format.fragmentFunction = library.makeFunction(name: fragment)
        format.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        format.depthAttachmentPixelFormat = .depth32Float
        if blending, let color = format.colorAttachments[0] {
            color.isBlendingEnabled = true
            color.sourceRGBBlendFactor = premultiplied ? .one : .sourceAlpha
            color.destinationRGBBlendFactor = .oneMinusSourceAlpha
            if premultiplied {
                color.sourceAlphaBlendFactor = .one
                color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            }
        }
        return try device.makeRenderPipelineState(descriptor: format)
    }

    func update(
        cloud: PointCloud, mesh: Mesh?, texturedMesh: TexturedMesh? = nil, splats: GaussianSplatCloud? = nil,
        orbit: SIMD2<Float>, zoom: Float
    ) {
        self.orbit = orbit
        self.zoom = zoom
        let key = ContentKey(cloud: cloud.id, mesh: mesh?.id, texturedMesh: texturedMesh?.id, splats: splats?.id)
        guard contentKey != key, let device else { return }
        contentKey = key
        points = nil
        pointCount = 0
        meshVertices = nil
        meshIndices = nil
        indexCount = 0
        texturedVertices = nil
        texturedVertexCount = 0
        atlasTexture = nil
        normalTexture = nil
        splatVertices = nil
        splatCenters = []
        splatOrder = nil
        sortedDirection = nil
        func normalized(_ position: SIMD3<Float>) -> SIMD4<Float> {
            SIMD4((position - cloud.center) / cloud.radius, 1)
        }
        func linear(_ rgb: SIMD3<UInt8>) -> SIMD4<Float> {
            SIMD4(Self.linearColors[Int(rgb.x)], Self.linearColors[Int(rgb.y)], Self.linearColors[Int(rgb.z)], 1)
        }

        if let splats, !splats.isEmpty {
            let inverseRadius = 1 / cloud.radius
            var vertices: [SplatVertex] = []
            vertices.reserveCapacity(splats.count)
            var centers: [SIMD3<Float>] = []
            centers.reserveCapacity(splats.count)
            for splat in splats.splats {
                let center = (splat.position - cloud.center) * inverseRadius
                // Σ = R diag(s²) Rᵀ, in normalized scene units.
                let rotation = simd_float3x3(splat.rotation.normalized)
                let scale = splat.scale * inverseRadius
                let scaled = simd_float3x3(rotation.columns.0 * scale.x, rotation.columns.1 * scale.y, rotation.columns.2 * scale.z)
                let sigma = scaled * scaled.transpose
                var color = linear(splat.color)
                color.w = 1
                vertices.append(SplatVertex(
                    position: SIMD4(center, min(max(splat.opacity, 0), 1)),
                    color: color,
                    covarianceA: SIMD4(sigma.columns.0.x, sigma.columns.1.x, sigma.columns.2.x, sigma.columns.1.y),
                    covarianceB: SIMD4(sigma.columns.2.y, sigma.columns.2.z, 0, 0)
                ))
                centers.append(center)
            }
            splatVertices = Self.buffer(vertices, device)
            splatCenters = splatVertices == nil ? [] : centers
        } else if let texturedMesh, !texturedMesh.mesh.indices.isEmpty,
           texturedMesh.uvs.count == texturedMesh.mesh.indices.count,
           texturedMesh.mesh.normals.count == texturedMesh.mesh.positions.count,
           let texture = Self.makeTexture(rgba: texturedMesh.textureRGBA, width: texturedMesh.textureWidth, height: texturedMesh.textureHeight, sRGB: true, device: device) {
            let m = texturedMesh.mesh
            let normalMap = texturedMesh.normalRGBA.flatMap {
                Self.makeTexture(rgba: $0, width: texturedMesh.textureWidth, height: texturedMesh.textureHeight, sRGB: false, device: device)
            }
            if fallbackNormalTexture == nil {
                fallbackNormalTexture = Self.makeTexture(rgba: [128, 128, 255, 255], width: 1, height: 1, sRGB: false, device: device)
            }
            let useNormals = normalMap != nil
            var vertices: [TexturedVertex] = []
            vertices.reserveCapacity(m.indices.count)
            for t in 0..<m.triangleCount {
                let c0 = t * 3
                let i0 = Int(m.indices[c0]), i1 = Int(m.indices[c0 + 1]), i2 = Int(m.indices[c0 + 2])
                let p0 = m.positions[i0], p1 = m.positions[i1], p2 = m.positions[i2]
                let uv0 = texturedMesh.uvs[c0], uv1 = texturedMesh.uvs[c0 + 1], uv2 = texturedMesh.uvs[c0 + 2]
                var tangent = SIMD4<Float>.zero
                if useNormals {
                    let e1 = p1 - p0, e2 = p2 - p0
                    let du1 = uv1.x - uv0.x, dv1 = uv1.y - uv0.y
                    let du2 = uv2.x - uv0.x, dv2 = uv2.y - uv0.y
                    let uvDet = du1 * dv2 - du2 * dv1
                    if abs(uvDet) > 1e-12 {
                        let invDet = 1 / uvDet
                        let rawT = (e1 * dv2 - e2 * dv1) * invDet
                        let rawB = (e2 * du1 - e1 * du2) * invDet
                        let tLen = simd_length(rawT)
                        if tLen > 1e-5 {
                            let unitT = rawT / tLen
                            let faceN = m.normals[i0]
                            let sign: Float = simd_dot(simd_cross(faceN, unitT), rawB) < 0 ? -1 : 1
                            tangent = SIMD4(unitT, sign)
                        }
                    }
                }
                for corner in 0..<3 {
                    let idx = Int(m.indices[c0 + corner])
                    let uv = texturedMesh.uvs[c0 + corner]
                    // OBJ V=0 is bottom; Metal texture V=0 is top.
                    vertices.append(TexturedVertex(
                        position: normalized(m.positions[idx]),
                        normal: SIMD4(m.normals[idx], 0),
                        tangent: tangent,
                        uv: SIMD2(uv.x, 1 - uv.y)
                    ))
                }
            }
            texturedVertices = Self.buffer(vertices, device)
            texturedVertexCount = texturedVertices == nil ? 0 : vertices.count
            atlasTexture = texture
            normalTexture = normalMap ?? fallbackNormalTexture
        } else if let mesh, !mesh.indices.isEmpty,
                  mesh.normals.count == mesh.positions.count, mesh.colors.count == mesh.positions.count {
            let vertices = mesh.positions.indices.map { index in
                MeshVertex(position: normalized(mesh.positions[index]), normal: SIMD4(mesh.normals[index], 0),
                           color: linear(mesh.colors[index]))
            }
            meshVertices = Self.buffer(vertices, device)
            meshIndices = Self.buffer(mesh.indices, device)
            indexCount = meshVertices == nil || meshIndices == nil ? 0 : mesh.indices.count
        } else {
            let vertices = cloud.points.map { PointVertex(position: normalized($0.position), color: linear($0.rgb)) }
            points = Self.buffer(vertices, device)
            pointCount = points == nil ? 0 : vertices.count
        }
    }

    /// Sorts splats from back to front along `direction` (the view's depth axis) with a 16-bit counting sort.
    private func sortSplats(along direction: SIMD3<Float>, device: any MTLDevice) {
        let count = splatCenters.count
        guard count > 0 else { return }
        if sortKeys.count != count {
            sortKeys = [Float](repeating: 0, count: count)
            sortBuckets = [UInt16](repeating: 0, count: count)
            sortOrder = [UInt32](repeating: 0, count: count)
        }
        var low = Float.infinity, high = -Float.infinity
        for index in 0..<count {
            let key = simd_dot(splatCenters[index], direction)
            sortKeys[index] = key
            low = min(low, key)
            high = max(high, key)
        }
        let buckets = 1 << 16
        let scale = high > low ? Float(buckets - 1) / (high - low) : 0
        sortStarts.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        for index in 0..<count {
            // Largest depth first: bucket 0 holds the farthest splats.
            let bucket = UInt16(min(max(((high - sortKeys[index]) * scale).rounded(), 0), Float(buckets - 1)))
            sortBuckets[index] = bucket
            sortStarts[Int(bucket) + 1] += 1
        }
        for bucket in 0..<buckets { sortStarts[bucket + 1] += sortStarts[bucket] }
        for index in 0..<count {
            let bucket = Int(sortBuckets[index])
            sortOrder[sortStarts[bucket]] = UInt32(index)
            sortStarts[bucket] += 1
        }
        // A fresh buffer, since frames still in flight may read the previous order.
        splatOrder = Self.buffer(sortOrder, device)
        sortedDirection = splatOrder == nil ? nil : direction
    }

    private static func makeTexture(
        rgba: [UInt8], width: Int, height: Int, sRGB: Bool, device: any MTLDevice
    ) -> MTLTexture? {
        guard width > 0, height > 0, rgba.count == width * height * 4 else { return nil }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: sRGB ? .rgba8Unorm_srgb : .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        rgba.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0,
                withBytes: base,
                bytesPerRow: width * 4
            )
        }
        return texture
    }

    private static func buffer<Element>(_ values: [Element], _ device: any MTLDevice) -> MTLBuffer? {
        values.withUnsafeBytes { bytes in
            guard let start = bytes.baseAddress, !bytes.isEmpty else { return nil }
            return device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared)
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let depth, let pass = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable, let command = queue?.makeCommandBuffer(),
              let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return }
        let size = view.drawableSize
        let ratio = Float(max(size.width, 1) / max(size.height, 1))
        let rotation = simd_float4x4(simd_quatf(angle: orbit.y, axis: SIMD3(1, 0, 0))
            * simd_quatf(angle: -orbit.x, axis: SIMD3(0, 1, 0)))
        let scale = 0.9 * zoom
        var projection = simd_float4x4(diagonal: SIMD4(scale / max(ratio, 1), -scale * min(ratio, 1), 0.08, 1))
        projection.columns.3.z = 0.5
        projection *= rotation
        encoder.setDepthStencilState(depth)

        if let splatPipeline, let splatVertices, let device, !splatCenters.isEmpty {
            // The view looks along +Z after `rotation`, so depth is the rotated Z row.
            let direction = SIMD3(rotation.columns.0.z, rotation.columns.1.z, rotation.columns.2.z)
            if splatOrder == nil || sortedDirection.map({ simd_dot($0, direction) < 0.9995 }) ?? true {
                sortSplats(along: direction, device: device)
            }
            if let splatOrder {
                var uniforms = SplatUniforms(
                    projection: projection, viewport: SIMD2(Float(max(size.width, 1)), Float(max(size.height, 1)))
                )
                encoder.setDepthStencilState(splatDepth)
                encoder.setRenderPipelineState(splatPipeline)
                encoder.setVertexBuffer(splatVertices, offset: 0, index: 0)
                encoder.setVertexBytes(&uniforms, length: MemoryLayout<SplatUniforms>.stride, index: 1)
                encoder.setVertexBuffer(splatOrder, offset: 0, index: 2)
                encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: splatCenters.count)
            }
        } else if let texturedPipeline, let texturedVertices, let atlasTexture, let normalTexture, texturedVertexCount > 0 {
            var uniforms = MeshUniforms(projection: projection, rotation: rotation)
            encoder.setRenderPipelineState(texturedPipeline)
            encoder.setVertexBuffer(texturedVertices, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            encoder.setFragmentTexture(atlasTexture, index: 0)
            encoder.setFragmentTexture(normalTexture, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: texturedVertexCount)
        } else if let meshPipeline, let meshVertices, let meshIndices, indexCount > 0 {
            var uniforms = MeshUniforms(projection: projection, rotation: rotation)
            encoder.setRenderPipelineState(meshPipeline)
            encoder.setVertexBuffer(meshVertices, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<MeshUniforms>.stride, index: 1)
            encoder.drawIndexedPrimitives(type: .triangle, indexCount: indexCount, indexType: .uint32,
                                          indexBuffer: meshIndices, indexBufferOffset: 0)
        } else if let pointPipeline, let points, pointCount > 0 {
            let density = min(max(sqrt(Float(pointCount) / 4_000), 1), 2.5)
            let pixels = Float(size.width / max(view.bounds.width, 1))
            var uniforms = PointUniforms(projection: projection, pointSize: min(max(pixels * 2.4 / density, 2), 8))
            encoder.setRenderPipelineState(pointPipeline)
            encoder.setVertexBuffer(points, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<PointUniforms>.stride, index: 1)
            encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: pointCount)
        }
        encoder.endEncoding()
        command.present(drawable)
        command.commit()
    }

    private static let linearColors: [Float] = (0...255).map { component in
        let value = Float(component) / 255
        return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
    }
}
#endif
