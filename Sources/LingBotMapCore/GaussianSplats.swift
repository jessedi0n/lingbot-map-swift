import Dispatch
import Foundation
import simd

/// One anisotropic 3D Gaussian in scene coordinates (X right, Y down, Z forward).
///
/// Surface Gaussians are flat discs: `scale.x` and `scale.y` are the standard deviations
/// along the tangent plane, and `scale.z` is the thin thickness along the surface normal,
/// which is the rotated Z axis.
public struct GaussianSplat: Sendable {
    public var position: SIMD3<Float>
    /// Standard deviations in meters along the rotated X, Y, and Z axes.
    public var scale: SIMD3<Float>
    /// Rotates the Gaussian's local axes into the scene.
    public var rotation: simd_quatf
    /// sRGB color.
    public var color: SIMD3<UInt8>
    /// Peak opacity, from 0 to 1.
    public var opacity: Float

    public init(position: SIMD3<Float>, scale: SIMD3<Float>, rotation: simd_quatf, color: SIMD3<UInt8>, opacity: Float) {
        self.position = position
        self.scale = scale
        self.rotation = rotation
        self.color = color
        self.opacity = opacity
    }

    /// The surface normal, which is the Gaussian's thin local Z axis.
    public var normal: SIMD3<Float> {
        rotation.act(SIMD3(0, 0, 1))
    }
}

/// A set of 3D Gaussian splats in scene coordinates, exportable as `.splat` or 3DGS `.ply`.
public struct GaussianSplatCloud: Identifiable, Sendable {
    public let id = UUID()
    public let splats: [GaussianSplat]

    public init(splats: [GaussianSplat]) {
        self.splats = splats
    }

    /// Reads an antimatter15 `.splat` binary archive (32 bytes per splat, Y up) written by `splatData()`,
    /// converting positions and rotations back into scene coordinates (X right, Y down, Z forward).
    public init(splatData data: Data) throws {
        guard data.count.isMultiple(of: 32) else {
            throw ReconstructionError.invalidGeometry
        }
        let count = data.count / 32
        var splats: [GaussianSplat] = []
        splats.reserveCapacity(count)
        try data.withUnsafeBytes { raw in
            var offset = 0
            func readFloat() -> Float {
                let bits = UInt32(raw[offset])
                    | (UInt32(raw[offset + 1]) << 8)
                    | (UInt32(raw[offset + 2]) << 16)
                    | (UInt32(raw[offset + 3]) << 24)
                offset += 4
                return Float(bitPattern: bits)
            }
            for index in 0..<count {
                if index.isMultiple(of: 8192) { try Task.checkCancellation() }
                let px = readFloat(), py = readFloat(), pz = readFloat()
                let sx = readFloat(), sy = readFloat(), sz = readFloat()
                let r = raw[offset], g = raw[offset + 1], b = raw[offset + 2], a = raw[offset + 3]
                offset += 4
                let rw = (Float(raw[offset]) - 128) / 128
                let rx = (Float(raw[offset + 1]) - 128) / 128
                let ry = (Float(raw[offset + 2]) - 128) / 128
                let rz = (Float(raw[offset + 3]) - 128) / 128
                offset += 4
                let rawQuat = simd_quatf(ix: rx, iy: ry, iz: rz, r: rw)
                let rotation = rawQuat.length > 1e-6 ? Self.yUp(rawQuat.normalized) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                splats.append(GaussianSplat(
                    position: Self.yUp(SIMD3(px, py, pz)),
                    scale: SIMD3(sx, sy, sz),
                    rotation: rotation,
                    color: SIMD3(r, g, b),
                    opacity: Float(a) / 255
                ))
            }
        }
        self.init(splats: splats)
    }

    public var isEmpty: Bool { splats.isEmpty }
    public var count: Int { splats.count }

    /// Spherical harmonics band 0 constant used by 3DGS for the DC color term.
    static let shC0: Float = 0.28209479177387814

    /// The scene's Y-down, Z-forward axes turned half a turn about X, as in the other PLY exports.
    @inline(__always)
    static func yUp(_ position: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3(position.x, -position.y, -position.z)
    }

    /// The same half turn about X applied to a rotation, normalized with a non-negative real part.
    @inline(__always)
    static func yUp(_ rotation: simd_quatf) -> simd_quatf {
        var turned = (simd_quatf(ix: 1, iy: 0, iz: 0, r: 0) * rotation).normalized
        if turned.real < 0 { turned = simd_quatf(vector: -turned.vector) }
        return turned
    }

    /// The antimatter15 `.splat` format used by WebGL splat viewers and SuperSplat: 32 bytes per
    /// splat, Y up, largest and most opaque splats first.
    ///
    /// Each splat stores position (3 × Float32), linear scale (3 × Float32), RGBA (4 × UInt8),
    /// and the rotation quaternion `(w, x, y, z)` mapped from −1...1 to 0...255.
    public func splatData() -> Data {
        let order = splats.indices.sorted { lhs, rhs in
            let a = splats[lhs], b = splats[rhs]
            let importanceA = a.scale.x * a.scale.y * a.scale.z * a.opacity
            let importanceB = b.scale.x * b.scale.y * b.scale.z * b.opacity
            return importanceA != importanceB ? importanceA > importanceB : lhs < rhs
        }
        var data = Data(count: splats.count * 32)
        data.withUnsafeMutableBytes { raw in
            var offset = 0
            func put(_ value: Float) {
                raw.storeBytes(of: value.bitPattern.littleEndian, toByteOffset: offset, as: UInt32.self)
                offset += 4
            }
            func put(_ value: UInt8) {
                raw[offset] = value
                offset += 1
            }
            for index in order {
                let splat = splats[index]
                let position = Self.yUp(splat.position)
                put(position.x)
                put(position.y)
                put(position.z)
                put(splat.scale.x)
                put(splat.scale.y)
                put(splat.scale.z)
                put(splat.color.x)
                put(splat.color.y)
                put(splat.color.z)
                put(UInt8((min(max(splat.opacity, 0), 1) * 255).rounded()))
                let rotation = Self.yUp(splat.rotation)
                for component in [rotation.real, rotation.imag.x, rotation.imag.y, rotation.imag.z] {
                    put(UInt8(min(max((component * 128 + 128).rounded(), 0), 255)))
                }
            }
        }
        return data
    }

    /// A binary little-endian 3D Gaussian Splatting PLY (as written by the reference 3DGS
    /// trainer, and read by SuperSplat, nerfstudio, and gsplat) with Y up.
    ///
    /// Colors are the band 0 spherical harmonics coefficient, opacity is a logit, scales are
    /// natural logarithms, and the rotation is `(w, x, y, z)`. Normals hold the surface normal.
    public func plyData() -> Data {
        let properties = [
            "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
        ]
        let header = "ply\nformat binary_little_endian 1.0\nelement vertex \(splats.count)\n"
            + properties.map { "property float \($0)\n" }.joined()
            + "end_header\n"
        let headerBytes = Array(header.utf8)
        let stride = properties.count * 4
        var data = Data(count: headerBytes.count + splats.count * stride)
        data.withUnsafeMutableBytes { raw in
            raw.copyBytes(from: headerBytes)
            var offset = headerBytes.count
            func put(_ value: Float) {
                raw.storeBytes(of: value.bitPattern.littleEndian, toByteOffset: offset, as: UInt32.self)
                offset += 4
            }
            for splat in splats {
                let position = Self.yUp(splat.position)
                let rotation = Self.yUp(splat.rotation)
                let normal = rotation.act(SIMD3(0, 0, 1))
                put(position.x)
                put(position.y)
                put(position.z)
                put(normal.x)
                put(normal.y)
                put(normal.z)
                for channel in [splat.color.x, splat.color.y, splat.color.z] {
                    put((Float(channel) / 255 - 0.5) / Self.shC0)
                }
                let alpha = min(max(splat.opacity, 1e-4), 1 - 1e-4)
                put(log(alpha / (1 - alpha)))
                put(log(max(splat.scale.x, 1e-7)))
                put(log(max(splat.scale.y, 1e-7)))
                put(log(max(splat.scale.z, 1e-7)))
                put(rotation.real)
                put(rotation.imag.x)
                put(rotation.imag.y)
                put(rotation.imag.z)
            }
        }
        return data
    }
}

/// Weighted surface samples that fall into one voxel.
private struct SplatAccumulator {
    var weight: Float = 0
    var count: Int32 = 0
    /// Sum of weighted offsets from the voxel center, which keeps second moments precise in Float32.
    var offset = SIMD3<Float>.zero
    /// Weighted second moments of the offsets: xx, yy, zz and xy, xz, yz.
    var diagonal = SIMD3<Float>.zero
    var crossTerms = SIMD3<Float>.zero
    var normal = SIMD3<Float>.zero
    var footprint: Float = 0
    var rgb = SIMD3<Float>.zero

    mutating func add(offset q: SIMD3<Float>, normal n: SIMD3<Float>, footprint f: Float, rgb c: SIMD3<Float>, weight w: Float) {
        weight += w
        count += 1
        offset += q * w
        diagonal += q * q * w
        crossTerms += SIMD3(q.x * q.y, q.x * q.z, q.y * q.z) * w
        normal += n * w
        footprint += f * w
        rgb += c * w
    }

    mutating func merge(_ other: SplatAccumulator) {
        weight += other.weight
        count += other.count
        offset += other.offset
        diagonal += other.diagonal
        crossTerms += other.crossTerms
        normal += other.normal
        footprint += other.footprint
        rgb += other.rgb
    }
}

extension ScanFusion {
    /// Builds oriented surface Gaussians (flat surfels) from the registered estimates. Call after `refine()`.
    ///
    /// Back-projects the consensus-filtered depth of every view, estimates normals from neighboring
    /// depth pixels, and merges the samples in a `voxelSize` hash grid. Each voxel becomes one disc
    /// along the surface whose radius follows the pixel footprint, whose thickness follows the spread
    /// along the normal, and whose opacity follows the observation weight and normal agreement.
    /// Colors come from the sharpest unoccluded view, using `keyframes` when provided.
    public func gaussianSplats(voxelSize: Float = 0.015, keyframes: [KeyframeImage] = []) throws -> GaussianSplatCloud {
        guard voxelSize > 0, !views.isEmpty else { return GaussianSplatCloud(splats: []) }
        let filteredDepths = views.count >= 3 ? try consensusFilteredDepths() : nil
        return try gaussianSplats(
            voxelSize: voxelSize, filteredDepths: filteredDepths, sampler: BestViewSampler(estimates: views, keyframes: keyframes)
        )
    }

    /// `gaussianSplats(voxelSize:keyframes:)` with the consensus-filtered depths and the color sampler already built.
    func gaussianSplats(voxelSize: Float, filteredDepths: [[Float]]?, sampler: BestViewSampler) throws -> GaussianSplatCloud {
        guard voxelSize > 0, !views.isEmpty else { return GaussianSplatCloud(splats: []) }
        let views = self.views
        let depths: [[Float]] = filteredDepths
            ?? views.map { view in
                (0..<(view.size.pixelCount)).map { pixel in
                    guard !view.isOnEdge(pixel), let distance = view.metricDepth(at: pixel) else { return 0 }
                    return distance
                }
            }
        try Task.checkCancellation()

        let perView = Self.parallelMap(Array(views.indices)) { index in
            Self.splatSamples(of: views[index], depth: depths[index], voxelSize: voxelSize)
        }
        try Task.checkCancellation()

        var cells: [SIMD3<Int32>: SplatAccumulator] = [:]
        cells.reserveCapacity((perView.map(\.count).max() ?? 0) * 2)
        for samples in perView {
            for (key, value) in samples {
                cells[key, default: SplatAccumulator()].merge(value)
            }
        }
        // A stable order makes exports reproducible across runs.
        let entries = cells.filter { $0.value.count >= 2 && $0.value.weight > 0 }.sorted { lhs, rhs in
            let a = lhs.key, b = rhs.key
            return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z
        }
        try Task.checkCancellation()

        let splats = Self.parallelMap(entries) { entry in
            Self.splat(from: entry.value, key: entry.key, voxelSize: voxelSize, sampler: sampler)
        }.compactMap(\.self)
        return GaussianSplatCloud(splats: splats)
    }

    /// Accumulates one view's valid depth pixels into voxels.
    private static func splatSamples(
        of view: DepthEstimate, depth: [Float], voxelSize: Float
    ) -> [SIMD3<Int32>: SplatAccumulator] {
        let size = view.size
        let width = size.width, height = size.height
        guard depth.count == size.pixelCount, size.shortEdge > 2 else { return [:] }
        let intrinsics = view.frame.intrinsics
        let transform = view.frame.transform
        let rotation = simd_float3x3(
            SIMD3(transform.columns.0.x, transform.columns.0.y, transform.columns.0.z),
            SIMD3(transform.columns.1.x, transform.columns.1.y, transform.columns.1.z),
            SIMD3(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
        )
        let rgb = view.depth.rgb
        let confidence = view.depth.confidence
        let hasColor = rgb.count == size.pixelCount * 4

        @inline(__always)
        func cameraPoint(_ pixel: Int, _ distance: Float) -> SIMD3<Float> {
            SIMD3((Float(pixel % width) - intrinsics.z) / intrinsics.x * distance,
                  (Float(pixel / width) - intrinsics.w) / intrinsics.y * distance,
                  distance)
        }
        /// A neighbor on the same surface, or nil across a depth step.
        @inline(__always)
        func neighbor(_ pixel: Int, _ distance: Float) -> SIMD3<Float>? {
            let other = depth[pixel]
            guard other > 0, abs(other - distance) <= distance * 0.04 + 0.004 else { return nil }
            return cameraPoint(pixel, other)
        }

        var cells: [SIMD3<Int32>: SplatAccumulator] = [:]
        for row in 1..<max(1, height - 1) {
            for column in 1..<max(1, width - 1) {
                let pixel = row * width + column
                let distance = depth[pixel]
                guard distance > 0 else { continue }
                let center = cameraPoint(pixel, distance)
                let left = neighbor(pixel - 1, distance), right = neighbor(pixel + 1, distance)
                let above = neighbor(pixel - width, distance), below = neighbor(pixel + width, distance)
                guard left != nil || right != nil, above != nil || below != nil else { continue }
                let horizontal = (right ?? center) - (left ?? center)
                let vertical = (below ?? center) - (above ?? center)
                var normal = simd_cross(horizontal, vertical)
                let length = simd_length(normal)
                guard length > 1e-12, length.isFinite else { continue }
                normal /= length
                // Face the camera, which sits at the camera-space origin.
                let toCamera = -center / simd_length(center)
                var facing = simd_dot(normal, toCamera)
                if facing < 0 {
                    normal = -normal
                    facing = -facing
                }
                guard facing > 0.08 else { continue }

                let world4 = transform * SIMD4(center, 1)
                let world = SIMD3(world4.x, world4.y, world4.z)
                let scaled = world / voxelSize
                guard abs(scaled.x) < 1_000_000, abs(scaled.y) < 1_000_000, abs(scaled.z) < 1_000_000 else { continue }
                let key = SIMD3(Int32(floor(scaled.x)), Int32(floor(scaled.y)), Int32(floor(scaled.z)))
                let voxelCenter = (SIMD3<Float>(Float(key.x), Float(key.y), Float(key.z)) + 0.5) * voxelSize
                // Meters covered by one pixel along the surface.
                let footprint = distance / (intrinsics.x * max(facing, 0.25))
                let pixelConfidence = confidence.indices.contains(pixel) && confidence[pixel].isFinite ? confidence[pixel] : 1.5
                let weight = min(max(pixelConfidence, 0), 8) / 8 * facing
                guard weight > 0 else { continue }
                let color = hasColor
                    ? SIMD3(Float(rgb[pixel * 4]), Float(rgb[pixel * 4 + 1]), Float(rgb[pixel * 4 + 2]))
                    : SIMD3<Float>(repeating: 128)
                cells[key, default: SplatAccumulator()].add(
                    offset: world - voxelCenter, normal: rotation * normal, footprint: footprint, rgb: color, weight: weight
                )
            }
        }
        return cells
    }

    /// Turns one voxel's samples into an oriented disc.
    private static func splat(
        from cell: SplatAccumulator, key: SIMD3<Int32>, voxelSize: Float, sampler: BestViewSampler
    ) -> GaussianSplat? {
        let weight = cell.weight
        let normalSum = cell.normal
        let normalLength = simd_length(normalSum)
        guard weight > 0, normalLength > 1e-6 else { return nil }
        let normal = normalSum / normalLength
        let mean = cell.offset / weight
        let voxelCenter = (SIMD3<Float>(Float(key.x), Float(key.y), Float(key.z)) + 0.5) * voxelSize
        let position = voxelCenter + mean
        guard position.x.isFinite, position.y.isFinite, position.z.isFinite else { return nil }

        // Spread of the samples along the normal: nᵀ (E[qqᵀ] − μμᵀ) n.
        let second = cell.diagonal / weight
        let cross = cell.crossTerms / weight
        let covariance = simd_float3x3(
            SIMD3(second.x - mean.x * mean.x, cross.x - mean.x * mean.y, cross.y - mean.x * mean.z),
            SIMD3(cross.x - mean.x * mean.y, second.y - mean.y * mean.y, cross.z - mean.y * mean.z),
            SIMD3(cross.y - mean.x * mean.z, cross.z - mean.y * mean.z, second.z - mean.z * mean.z)
        )
        let normalVariance = max(simd_dot(normal, covariance * normal), 0)

        // Neighboring voxels sit one voxel apart, so a tangent deviation of about half a voxel
        // closes the gaps; far or grazing views with larger pixels widen it.
        let footprint = cell.footprint / weight
        let tangent = min(max(0.55 * voxelSize, footprint), 1.5 * voxelSize)
        let thickness = min(max(normalVariance.squareRoot(), 0.1 * tangent), 0.5 * tangent)

        // Agreement of the normals: 1 on a clean plane, lower on noise and corners.
        let coherence = normalLength / weight
        let opacity = min(max((1 - exp(-weight / 1.5)) * (0.25 + 0.75 * coherence), 0.02), 0.99)

        let reference: SIMD3<Float> = abs(normal.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
        let axisX = simd_normalize(simd_cross(reference, normal))
        let axisY = simd_cross(normal, axisX)
        let rotation = simd_quatf(simd_float3x3(axisX, axisY, normal)).normalized

        let fallback = cell.rgb / weight
        let color = sampler.sample(position: position, normal: normal) ?? SIMD3(
            UInt8(clamping: Int(fallback.x.rounded())),
            UInt8(clamping: Int(fallback.y.rounded())),
            UInt8(clamping: Int(fallback.z.rounded()))
        )
        return GaussianSplat(
            position: position, scale: SIMD3(tangent, tangent, thickness),
            rotation: rotation, color: color, opacity: opacity
        )
    }
}
