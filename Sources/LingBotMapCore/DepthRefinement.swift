import simd

/// Settings for the optional RGB-guided depth filter and TSDF incidence weighting.
public struct DepthRefinementOptions: Sendable, Equatable {
    public var radius: Int
    public var sigmaSpatial: Float
    /// Per-channel standard deviation in normalized RGB units.
    public var sigmaColor: Float
    /// Maximum depth difference as a fraction of the nearer sample's depth.
    public var sigmaDepthRatio: Float
    public var grazingAngleWeighting: Bool

    public init(
        radius: Int = 2, sigmaSpatial: Float = 1.5, sigmaColor: Float = 0.08,
        sigmaDepthRatio: Float = 0.03, grazingAngleWeighting: Bool = true
    ) {
        self.radius = radius
        self.sigmaSpatial = sigmaSpatial
        self.sigmaColor = sigmaColor
        self.sigmaDepthRatio = sigmaDepthRatio
        self.grazingAngleWeighting = grazingAngleWeighting
    }
}

public enum DepthRefiner {
    /// Smooths metric camera-Z depths within a surface, guided by packed RGB or RGBA.
    /// Invalid samples retain their input values and never contribute to nearby pixels.
    public static func refine(
        depth: [Float], rgb: [UInt8], side: Int, options: DepthRefinementOptions = .init()
    ) -> [Float] {
        refine(depth: depth, rgb: rgb, size: FrameSize(square: side), options: options)
    }

    public static func refine(
        depth: [Float], rgb: [UInt8], size: FrameSize, options: DepthRefinementOptions = .init()
    ) -> [Float] {
        let width = size.width, height = size.height
        let (count, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, size.shortEdge > 1, depth.count == count, options.radius > 0,
              options.sigmaSpatial.isFinite, options.sigmaSpatial > 0,
              options.sigmaColor.isFinite, options.sigmaColor > 0,
              options.sigmaDepthRatio.isFinite, options.sigmaDepthRatio > 0
        else { return depth }
        let channels = rgb.count / count
        guard (channels == 3 || channels == 4), rgb.count % count == 0 else { return depth }

        let radius = min(options.radius, max(width, height) - 1)
        let spatial = (0...radius).map { offset in
            let normalized = Float(offset) / options.sigmaSpatial
            return exp(-0.5 * normalized * normalized)
        }
        let color = (0...255).map { difference -> Float in
            let normalized = (Float(difference) / 255) / options.sigmaColor
            return exp(-0.5 * normalized * normalized)
        }
        let depthSteps = 128
        let range = (0...depthSteps).map { step in
            let normalized = Float(step) / Float(depthSteps)
            return exp(-0.5 * normalized * normalized)
        }
        var result = depth
        for row in 0..<height {
            for column in 0..<width {
                let pixel = row * width + column
                let center = depth[pixel]
                guard center.isFinite, center > 0 else { continue }
                let base = pixel * channels
                let red = Int(rgb[base]), green = Int(rgb[base + 1]), blue = Int(rgb[base + 2])
                var weightedDelta: Float = 0
                var total: Float = 1 // The center sample has unit weight and zero delta.
                for y in max(row - radius, 0)...min(row + radius, height - 1) {
                    let rowWeight = spatial[abs(y - row)]
                    for x in max(column - radius, 0)...min(column + radius, width - 1) {
                        let neighbor = y * width + x
                        let sample = depth[neighbor]
                        guard neighbor != pixel, sample.isFinite, sample > 0 else { continue }
                        let delta = sample - center
                        let ratio = abs(delta) / min(sample, center)
                        guard ratio <= options.sigmaDepthRatio else { continue }

                        let neighborBase = neighbor * channels
                        let colorWeight = color[abs(Int(rgb[neighborBase]) - red)]
                            * color[abs(Int(rgb[neighborBase + 1]) - green)]
                            * color[abs(Int(rgb[neighborBase + 2]) - blue)]
                        let depthWeight = range[Int((ratio / options.sigmaDepthRatio) * Float(depthSteps))]
                        let weight = rowWeight * spatial[abs(x - column)] * colorWeight * depthWeight
                        weightedDelta += delta * weight
                        total += weight
                    }
                }
                result[pixel] = center + weightedDelta / total
            }
        }
        return result
    }

    /// Cosine of the angle between the camera ray and the local surface normal.
    /// Invalid pixels receive zero. Valid pixels without enough neighbors retain full weight,
    /// and a small positive floor keeps nearly tangent observations usable.
    public static func grazingWeights(depth: [Float], side: Int, intrinsics: SIMD4<Float>) -> [Float] {
        grazingWeights(depth: depth, size: FrameSize(square: side), intrinsics: intrinsics)
    }

    public static func grazingWeights(depth: [Float], size: FrameSize, intrinsics: SIMD4<Float>) -> [Float] {
        let width = size.width, height = size.height
        let (count, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, size.shortEdge > 0, depth.count == count else { return [] }
        let validIntrinsics = intrinsics.x > 0 && intrinsics.y > 0
            && (0..<4).allSatisfy { intrinsics[$0].isFinite }
        var weights = [Float](repeating: 0, count: count)
        for row in 0..<height {
            let y = (Float(row) - intrinsics.w) / intrinsics.y
            for column in 0..<width {
                let pixel = row * width + column
                let center = depth[pixel]
                guard center.isFinite, center > 0 else { continue }
                weights[pixel] = 1
                guard validIntrinsics else { continue }

                // Inverse Z is affine across an image of a plane. Fit its local slope using
                // centered differences, or one-sided differences next to a hole or depth edge.
                let inverse = 1 / center
                func slope(before: Float, after: Float) -> Float? {
                    let tolerance = 0.1 * center
                    let hasBefore = before > 0 && abs(before - center) <= tolerance
                    let hasAfter = after > 0 && abs(after - center) <= tolerance
                    if hasBefore && hasAfter { return (1 / after - 1 / before) * 0.5 }
                    if hasAfter { return 1 / after - inverse }
                    if hasBefore { return inverse - 1 / before }
                    return nil
                }
                guard let dx = slope(
                    before: column > 0 ? depth[pixel - 1] : 0,
                    after: column + 1 < width ? depth[pixel + 1] : 0
                ), let dy = slope(
                    before: row > 0 ? depth[pixel - width] : 0,
                    after: row + 1 < height ? depth[pixel + width] : 0
                ) else { continue }
                let x = (Float(column) - intrinsics.z) / intrinsics.x
                let ray = SIMD3(x, y, 1)
                let nx = dx * intrinsics.x, ny = dy * intrinsics.y
                let normal = SIMD3(nx, ny, inverse - x * nx - y * ny)
                let cosine = inverse / (simd_length(normal) * simd_length(ray))
                if cosine.isFinite { weights[pixel] = min(1, max(0.05, cosine)) }
            }
        }
        return weights
    }
}
