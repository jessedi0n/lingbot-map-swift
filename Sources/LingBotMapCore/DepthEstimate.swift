import simd

/// One network depth estimate of one camera view. Views shared by two windows
/// keep both estimates, so registration and fusion can compare them.
struct DepthEstimate: Sendable {
    let image: MatchImage
    let depth: DepthObservation
    let window: Int
    var correction: DepthCorrection
    var anchors: [DepthCorrection.Sample]
    /// Whether the scale rests on triangulated points or on views that do.
    var isAnchored: Bool

    var frame: ScanFrame { image.frame }
    var size: FrameSize { depth.size }
    private var width: Int { size.width }
    private var height: Int { size.height }

    func metricDepth(at pixel: Int, minimumConfidence: Float = 1.5) -> Float? {
        let confidence = depth.confidence[pixel]
        let distance = correction.depth(depth.depth[pixel], at: pixel)
        guard confidence.isFinite, confidence >= minimumConfidence, (0.15...12).contains(distance) else { return nil }
        return distance
    }

    func position(of pixel: Int, distance: Float) -> SIMD3<Float> {
        let intrinsics = frame.intrinsics
        let x = (Float(pixel % width) - intrinsics.z) / intrinsics.x * distance
        let y = (Float(pixel / width) - intrinsics.w) / intrinsics.y * distance
        let world = frame.transform * SIMD4(x, y, distance, 1)
        return SIMD3(world.x, world.y, world.z)
    }

    func project(_ point: SIMD3<Float>) -> (pixel: Int, distance: Float)? {
        let camera = image.worldToCamera * SIMD4(point, 1)
        guard camera.z > 0.15 else { return nil }
        let intrinsics = frame.intrinsics
        let x = (camera.x / camera.z * intrinsics.x + intrinsics.z).rounded()
        let y = (camera.y / camera.z * intrinsics.y + intrinsics.w).rounded()
        let lastX = Float(width - 1), lastY = Float(height - 1)
        guard x >= 1, y >= 1, x < lastX, y < lastY else { return nil }
        return (Int(y) * width + Int(x), camera.z)
    }

    /// Pixels on a depth edge mix two surfaces.
    func isOnEdge(_ pixel: Int) -> Bool {
        let x = pixel % width, y = pixel / width
        guard x >= 1, y >= 1, x < width - 1, y < height - 1 else { return true }
        func value(_ pixel: Int) -> Float { correction.depth(depth.depth[pixel], at: pixel) }
        let left = value(pixel - 1), right = value(pixel + 1), above = value(pixel - width), below = value(pixel + width)
        let nearest = min(left, right, above, below)
        let farthest = max(left, right, above, below)
        // Finer pixels span less depth on the same slanted surface.
        let limit = 1 + 0.12 * Float(ModelInput.previewSide) / Float(size.shortEdge)
        return nearest <= 0 || farthest > nearest * limit
    }

    /// Where another view’s surface lands in this view, with the depth it implies here.
    func samples(from other: DepthEstimate, weight: Float = 1) -> [DepthCorrection.Sample] {
        let width = other.size.width, height = other.size.height
        var result: [DepthCorrection.Sample] = []
        for row in stride(from: height / 28, to: height, by: max(1, height / 14)) {
            for column in stride(from: width / 28, to: width, by: max(1, width / 14)) {
                let source = row * width + column
                guard let distance = other.metricDepth(at: source, minimumConfidence: 2), !other.isOnEdge(source),
                      let (pixel, metric) = project(other.position(of: source, distance: distance)),
                      depth.confidence[pixel] >= 2, depth.depth[pixel].isFinite, depth.depth[pixel] > 0,
                      (0.15...12).contains(metric), !isOnEdge(pixel) else { continue }
                result.append(.init(pixel: pixel, predicted: depth.depth[pixel], metric: metric, weight: weight))
            }
        }
        return result
    }
}
