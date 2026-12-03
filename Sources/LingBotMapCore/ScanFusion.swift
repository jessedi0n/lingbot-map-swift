import Dispatch
import OSLog
import simd

/// Registers depth windows against tracked camera poses and fuses them into one point cloud.
public actor ScanFusion {
    private struct Voxel {
        var position = SIMD3<Float>.zero
        var color = SIMD3<Float>.zero
        var weight: Float = 0

        mutating func add(_ point: SIMD3<Float>, rgb: SIMD3<Float>, weight value: Float) {
            position += point * value
            color += rgb * value
            weight += value
        }

        var point: ColoredPoint {
            let rgb = color / weight
            return ColoredPoint(position: position / weight, rgb: SIMD3(
                UInt8(clamping: Int(rgb.x.rounded())),
                UInt8(clamping: Int(rgb.y.rounded())),
                UInt8(clamping: Int(rgb.z.rounded()))
            ))
        }
    }

    private struct Cell: Hashable {
        let x: Int32
        let y: Int32
        let z: Int32

        init?(_ point: SIMD3<Float>, size: Float) {
            let scaled = point / size
            guard abs(scaled.x) < 100_000, abs(scaled.y) < 100_000, abs(scaled.z) < 100_000 else { return nil }
            (x, y, z) = (Int32(floor(scaled.x)), Int32(floor(scaled.y)), Int32(floor(scaled.z)))
        }
    }

    private var images: [Int: MatchImage] = [:]
    private(set) var views: [DepthEstimate] = [] {
        didSet { cachedConsensusDepths = nil }
    }
    private var cachedConsensusDepths: [[Float]]?
    /// Windows without a trustworthy scale so far.
    private var deferred: [[DepthEstimate]] = []
    var deferredCount: Int { deferred.count }
    /// The incrementally fused surface shown during the scan.
    var live: LiveSurface?
    private var windowCount = 0
    private let logger = Logger(subsystem: "LingBotMap", category: "fusion")

    public init() {}

    /// Compiles the Metal TSDF compute pipelines on a background queue ahead of the first GPU mesh rebuild.
    public nonisolated static func prepareGPU() {
        MetalTSDFIntegrator.warmUp()
    }

    /// IDs of the views with registered depth.
    public var mappedFrameIDs: Set<Int> { Set(views.map(\.frame.id)) }

    /// Makes a captured view available for triangulation before its depth is known.
    ///
    /// The live preview can skip views to keep up with capture. Their images still give the
    /// windows around them parallax to triangulate against.
    public func addImage(_ frame: ScanFrame) {
        if images[frame.id] == nil { images[frame.id] = MatchImage(frame) }
    }

    /// Registers a window for the final pass without building a preview.
    public func register(frames: [ScanFrame], depth: [DepthObservation]) throws {
        _ = try insert(frames: frames, depth: depth)
    }

    /// Registers a window and returns the refreshed preview with the number of registered views.
    public func add(frames: [ScanFrame], depth: [DepthObservation]) throws -> (preview: PointCloud, viewCount: Int) {
        guard try insert(frames: frames, depth: depth) else { throw ReconstructionError.unstableDepth }
        return (try preview(), mappedFrameIDs.count)
    }

    /// Registers a window and builds the live TSDF mesh in one actor turn, optionally skipping the
    /// preview point-cloud rebuild once a live mesh is already on screen.
    public func addLive(
        frames: [ScanFrame],
        depth: [DepthObservation],
        includePreview: Bool = true,
        liveVoxelSize: Float = 0.03
    ) throws -> (preview: PointCloud?, mesh: Mesh?, viewCount: Int) {
        guard try insert(frames: frames, depth: depth) else { throw ReconstructionError.unstableDepth }
        let cloud = includePreview ? try preview() : nil
        let surface = try? liveMesh(voxelSize: liveVoxelSize)
        return (cloud, surface, mappedFrameIDs.count)
    }

    private func insert(frames: [ScanFrame], depth: [DepthObservation]) throws -> Bool {
        try Task.checkCancellation()
        guard frames.count == ModelInput.framesPerWindow, depth.count == ModelInput.framesPerWindow else {
            throw ReconstructionError.unstableDepth
        }
        guard zip(frames, depth).allSatisfy({ frame, observation in
            frame.size == observation.size && frame.size.shortEdge > 0
                && frame.rgb.count == frame.size.pixelCount * 4
                && observation.rgb.count == frame.rgb.count
                && observation.depth.count == frame.size.pixelCount
                && observation.confidence.count == frame.size.pixelCount
        }) else { throw ReconstructionError.invalidFrame }
        let started = ContinuousClock.now
        for frame in frames where images[frame.id] == nil { images[frame.id] = MatchImage(frame) }
        let window = try triangulate(frames: frames, depth: depth)
        let priorCount = views.count
        let registered = register(window)
        if registered {
            retryDeferred()
            // Align only the newly added estimates and their spatial neighbors during live capture
            // so per-window cost stays O(1) on long scans; `refine()` runs global alignment.
            let added = min(priorCount, views.count)..<views.count
            try align(passes: 1, onlyNear: added.isEmpty ? nil : added)
        } else {
            deferred.append(window)
        }
        let anchored = views.count(where: \.isAnchored)
        logger.notice("Registration \(started.duration(to: .now), privacy: .public): \(registered ? "accepted" : "deferred", privacy: .public), \(anchored, privacy: .public) of \(self.views.count, privacy: .public) estimates anchored")
        return registered
    }

    /// Frees the incremental live TSDF volume, for example before starting the detail pass.
    public func releaseLiveSurface() {
        live = nil
    }

    /// Retries deferred windows, re-triangulates across all views, aligns overlapping estimates,
    /// drops inconsistent depth, and merges the scan into one voxel-filtered point cloud.
    public func refine() throws -> PointCloud {
        let started = ContinuousClock.now
        // Meshing usually follows; compile the TSDF kernel while registration finishes.
        MetalTSDFIntegrator.warmUp()
        for index in deferred.indices {
            deferred[index] = try triangulate(frames: deferred[index].map(\.frame), depth: deferred[index].map(\.depth))
        }
        retryDeferred()
        try refreshAnchors()
        try align(passes: 4)
        try removeInconsistentViews()
        let cloud = try fuse()
        logger.notice("Final registration and fusion \(started.duration(to: .now), privacy: .public)")
        return cloud
    }

    // MARK: - Registration

    private func triangulate(frames: [ScanFrame], depth: [DepthObservation]) throws -> [DepthEstimate] {
        try Task.checkCancellation()
        let all = images.values.sorted { $0.frame.id < $1.frame.id }
        windowCount += 1
        let window = windowCount
        let pairs = zip(frames, depth).map { frame, depth in
            let cached = images[frame.id].flatMap { $0.frame.size == frame.size ? $0 : nil }
            return (image: cached ?? MatchImage(frame), depth: depth)
        }
        let anchorsList = Self.parallelMap(pairs) { pair in
            DepthAnchors.find(in: pair.image, others: all.filter { $0.frame.id != pair.image.frame.id }, depth: pair.depth.depth)
        }
        try Task.checkCancellation()
        return zip(pairs, anchorsList).map { pair, anchors in
            DepthEstimate(image: pair.image, depth: pair.depth, window: window,
                          correction: DepthCorrection(size: pair.depth.size, scale: 1), anchors: anchors, isAnchored: true)
        }
    }

    private func register(_ window: [DepthEstimate]) -> Bool {
        var window = window
        // The three depth maps share one gauge, so their triangulated points vote together.
        if let fit = DepthCorrection.consensus(window.flatMap(\.anchors), minimum: 40, size: window[0].size) {
            for index in window.indices {
                let correction = DepthCorrection(size: window[index].size, scale: fit.correction.scale, shift: fit.correction.shift)
                window[index].anchors = Self.inliers(window[index].anchors, of: correction, tolerance: 0.15)
                window[index].correction = correction.refined(with: window[index].anchors)
            }
        } else if let (correction, isAnchored) = overlapCorrection(for: window) {
            for index in window.indices {
                window[index].correction = DepthCorrection(size: window[index].size, scale: correction.scale, shift: correction.shift)
                window[index].anchors = []
                window[index].isAnchored = isAnchored
            }
        } else if !views.contains(where: \.isAnchored),
                  let scale = Self.translationScale(of: window) {
            // Plain surfaces give no triangulation. Keep one relative scan going
            // until a window with image detail can supply its metric scale.
            guard views.isEmpty else { return false }
            for index in window.indices {
                window[index].correction = DepthCorrection(size: window[index].size, scale: scale)
                window[index].anchors = []
                window[index].isAnchored = false
            }
        } else {
            return false
        }

        if window[0].isAnchored { anchorProvisionalViews(to: window) }
        views += window
        return true
    }

    private static func inliers(
        _ samples: [DepthCorrection.Sample], of correction: DepthCorrection, tolerance: Float
    ) -> [DepthCorrection.Sample] {
        samples.filter { abs(correction.depth($0.predicted, at: $0.pixel) - $0.metric) <= tolerance * $0.metric }
    }

    private func overlapCorrection(for window: [DepthEstimate]) -> (DepthCorrection, Bool)? {
        for anchoredOnly in [true, false] {
            let known = views.filter { $0.isAnchored || !anchoredOnly }
            let samples = window.flatMap { view in
                Self.neighbors(of: view, in: known).flatMap { view.samples(from: $0) }
            }
            if let fit = DepthCorrection.consensus(samples, minimum: 80, size: window[0].size) { return (fit.correction, anchoredOnly) }
        }
        return nil
    }

    private func retryDeferred() {
        var waiting = -1
        while deferred.count != waiting {
            waiting = deferred.count
            let windows = deferred
            deferred = []
            for window in windows where !register(window) { deferred.append(window) }
        }
    }

    /// Moves estimates that were only relative onto the first metric window that overlaps them.
    private func anchorProvisionalViews(to window: [DepthEstimate]) {
        guard views.contains(where: { !$0.isAnchored }) else { return }
        let samples = views.filter { !$0.isAnchored }.flatMap { view in
            window.flatMap { other in
                view.samples(from: other).map { sample in
                    DepthCorrection.Sample(
                        pixel: sample.pixel, predicted: view.correction.depth(sample.predicted, at: sample.pixel),
                        metric: sample.metric
                    )
                }
            }
        }
        guard let fit = DepthCorrection.consensus(samples, minimum: 80, size: window[0].size)?.correction else {
            // Without overlap there is no way to place them.
            let unplaced = Dictionary(grouping: views.filter { !$0.isAnchored }, by: \.window)
            deferred += unplaced.sorted { $0.key < $1.key }.map(\.value)
            views.removeAll { !$0.isAnchored }
            return
        }
        for index in views.indices where !views[index].isAnchored {
            let old = views[index].correction
            views[index].correction = DepthCorrection(
                size: old.size, scale: old.scale * fit.scale, shift: old.shift * fit.scale + fit.shift, tilt: old.tilt * fit.scale
            )
            views[index].isAnchored = true
        }
    }

    // Used only before any metric window exists, and only when all ratios agree.
    private static func translationScale(of window: [DepthEstimate]) -> Float? {
        var ratios: [Float] = []
        for i in 0..<2 {
            for j in (i + 1)..<3 {
                let tracked = simd_distance(window[j].frame.position, window[i].frame.position)
                let predicted = simd_distance(window[j].depth.translation, window[i].depth.translation)
                if tracked >= 0.045, predicted >= 0.025 { ratios.append(tracked / predicted) }
            }
        }
        ratios.sort()
        guard ratios.count >= 2, ratios[ratios.count - 1] < 1.8 * ratios[0] else { return nil }
        let scale = ratios[ratios.count / 2]
        return (0.015...50).contains(scale) ? scale : nil
    }

    static func neighbors(of view: DepthEstimate, in candidates: [DepthEstimate], limit: Int = 8) -> [DepthEstimate] {
        func separation(_ other: DepthEstimate) -> Float {
            let facing = simd_dot(other.frame.transform.columns.2, view.frame.transform.columns.2)
            return simd_distance(other.frame.position, view.frame.position) + 2 * (1 - facing)
        }
        return Array(candidates.lazy.filter {
            !($0.window == view.window && $0.frame.id == view.frame.id)
                && simd_dot($0.frame.transform.columns.2, view.frame.transform.columns.2) > 0.5
        }.sorted { separation($0) < separation($1) }.prefix(limit))
    }

    /// Triangulates again once every frame is known. Early windows only had narrow baselines.
    private func refreshAnchors() throws {
        try Task.checkCancellation()
        let all = images.values.sorted { $0.frame.id < $1.frame.id }
        let anchoredIndices = views.indices.filter { views[$0].isAnchored }
        let tasks = anchoredIndices.map { index -> (index: Int, image: MatchImage, depth: [Float], correction: DepthCorrection) in
            let view = views[index]
            return (index, view.image, view.depth.depth, view.correction)
        }
        let refreshed = Self.parallelMap(tasks) { task -> (index: Int, inliers: [DepthCorrection.Sample])? in
            let others = all.filter { $0.frame.id != task.image.frame.id }
            let anchors = DepthAnchors.find(in: task.image, others: others, depth: task.depth)
            let inliers = Self.inliers(anchors, of: task.correction, tolerance: 0.15)
            // Matches that mostly contradict the current depth are not evidence.
            guard inliers.count >= 24, inliers.count * 2 >= anchors.count else { return nil }
            return (task.index, inliers)
        }
        try Task.checkCancellation()
        for update in refreshed {
            if let update { views[update.index].anchors = update.inliers }
        }
    }

    /// Removes the remaining drift between overlapping estimates. Triangulated
    /// points keep the whole scan from shrinking or stretching as they agree.
    private func align(passes: Int, onlyNear focus: Range<Int>? = nil) throws {
        let activeIndices: [Int]
        if let focus, views.count > 24 {
            var affected = Set(focus)
            for index in focus {
                for neighbor in Self.neighborIndices(of: index, in: views) {
                    affected.insert(neighbor)
                }
            }
            activeIndices = affected.sorted()
        } else {
            activeIndices = Array(views.indices)
        }
        let neighborMap = Dictionary(uniqueKeysWithValues: activeIndices.map { ($0, Self.neighborIndices(of: $0, in: views)) })
        for _ in 0..<passes {
            for index in activeIndices {
                try Task.checkCancellation()
                // The first provisional view fixes the gauge of a scan without anchors.
                if !views[0].isAnchored, index == 0 { continue }
                let view = views[index]
                var samples = view.anchors
                for otherIndex in neighborMap[index] ?? [] {
                    // Larger differences are other surfaces or failed estimates, not drift.
                    samples += Self.inliers(view.samples(from: views[otherIndex], weight: 0.3), of: view.correction, tolerance: 0.15)
                }
                views[index].correction = view.correction.refined(with: samples)
            }
        }
    }

    private static func neighborIndices(of index: Int, in views: [DepthEstimate], limit: Int = 8) -> [Int] {
        let view = views[index]
        func separation(_ otherIndex: Int) -> Float {
            let other = views[otherIndex]
            let facing = simd_dot(other.frame.transform.columns.2, view.frame.transform.columns.2)
            return simd_distance(other.frame.position, view.frame.position) + 2 * (1 - facing)
        }
        return Array(views.indices.lazy.filter { otherIndex in
            let other = views[otherIndex]
            return !(other.window == view.window && other.frame.id == view.frame.id)
                && simd_dot(other.frame.transform.columns.2, view.frame.transform.columns.2) > 0.5
        }.sorted { separation($0) < separation($1) }.prefix(limit))
    }

    private static func neighborIndices(in views: [DepthEstimate], limit: Int = 8) -> [[Int]] {
        views.indices.map { neighborIndices(of: $0, in: views, limit: limit) }
    }

    /// Drops an estimate that still disagrees with most of the views that see the same surfaces.
    private func removeInconsistentViews() throws {
        var rejected: Set<Int> = []
        for (index, view) in views.enumerated() {
            try Task.checkCancellation()
            var agreeing = 0, conflicting = 0
            for other in Self.neighbors(of: view, in: views) where other.window != view.window {
                let errors = view.samples(from: other).map {
                    abs(view.correction.depth($0.predicted, at: $0.pixel) / $0.metric - 1)
                }.sorted()
                guard errors.count >= 30 else { continue }
                if errors[errors.count / 2] > 0.12 { conflicting += 1 } else { agreeing += 1 }
            }
            if conflicting >= 2, conflicting > 2 * agreeing { rejected.insert(index) }
        }
        // If most of the scan disagrees, there is no majority to trust.
        guard !rejected.isEmpty, rejected.count * 3 <= views.count else { return }
        views = views.indices.filter { !rejected.contains($0) }.map { views[$0] }
        logger.notice("Removed \(rejected.count, privacy: .public) inconsistent depth estimates")
    }

    // MARK: - Point clouds

    private func preview() throws -> PointCloud {
        var cells: [Cell: Voxel] = [:]
        var shown: Set<Int> = []
        for view in views.reversed() where shown.insert(view.frame.id).inserted {
            let size = view.size
            let width = size.width, height = size.height
            for row in stride(from: 2, to: height, by: 4) {
                for column in stride(from: 2, to: width, by: 4) {
                    let pixel = row * width + column
                    guard let distance = view.metricDepth(at: pixel), !view.isOnEdge(pixel) else { continue }
                    Self.add(view, pixel, distance, voxelSize: 0.025, to: &cells)
                }
            }
        }
        return try PointCloud(points: cells.values.map(\.point))
    }

    private struct PreparedView: Sendable {
        let size: FrameSize
        var width: Int { size.width }
        var height: Int { size.height }
        let transform: simd_float4x4
        let worldToCamera: simd_float4x4
        let intrinsics: SIMD4<Float>
        /// Corrected metric depth (confidence >= 1.5, in 0.15...12), or 0 when invalid.
        let depth: [Float]
        /// 1 when the pixel is on a depth edge or image border, 0 otherwise.
        let edge: [UInt8]
        /// Corrected metric depth when not on an edge and confidence >= 2, else 0.
        let highConfDepth: [Float]

        init(_ view: DepthEstimate) {
            let size = view.size
            let width = size.width, height = size.height
            self.size = size
            self.transform = view.frame.transform
            self.worldToCamera = view.image.worldToCamera
            self.intrinsics = view.frame.intrinsics
            let count = size.pixelCount
            let scale = view.correction.scale
            let shift = view.correction.shift
            let tilt = view.correction.tilt
            let half = Float(width) / 2
            let rawDepth = view.depth.depth
            let confidence = view.depth.confidence
            let limit = 1 + 0.12 * Float(ModelInput.previewSide) / Float(size.shortEdge)

            var corrected = [Float](repeating: 0, count: count)
            var validDepth = [Float](repeating: 0, count: count)
            for row in 0..<height {
                let offsetY = Float(row) / (Float(height) / 2) - 1
                let rowScale = scale + tilt.y * offsetY
                let rowBase = row * width
                for column in 0..<width {
                    let pixel = rowBase + column
                    let offsetX = Float(column) / half - 1
                    let distance = rawDepth[pixel] * (rowScale + tilt.x * offsetX) + shift
                    corrected[pixel] = distance
                    let conf = confidence[pixel]
                    if conf.isFinite, conf >= 1.5, (0.15...12).contains(distance) {
                        validDepth[pixel] = distance
                    }
                }
            }

            var edgeMask = [UInt8](repeating: 1, count: count)
            var highConf = [Float](repeating: 0, count: count)
            for row in 1..<max(1, height - 1) {
                let rowBase = row * width
                for column in 1..<max(1, width - 1) {
                    let pixel = rowBase + column
                    let left = corrected[pixel - 1], right = corrected[pixel + 1]
                    let above = corrected[pixel - width], below = corrected[pixel + width]
                    let nearest = min(left, right, above, below)
                    let farthest = max(left, right, above, below)
                    if nearest > 0, farthest <= nearest * limit {
                        edgeMask[pixel] = 0
                        let distance = validDepth[pixel]
                        if distance > 0, confidence[pixel] >= 2 {
                            highConf[pixel] = distance
                        }
                    }
                }
            }
            self.depth = validDepth
            self.edge = edgeMask
            self.highConfDepth = highConf
        }

        @inline(__always)
        func position(of pixel: Int, distance: Float) -> SIMD3<Float> {
            let x = (Float(pixel % width) - intrinsics.z) / intrinsics.x * distance
            let y = (Float(pixel / width) - intrinsics.w) / intrinsics.y * distance
            let world = transform * SIMD4(x, y, distance, 1)
            return SIMD3(world.x, world.y, world.z)
        }

        @inline(__always)
        func project(_ point: SIMD3<Float>) -> (pixel: Int, distance: Float)? {
            let camera = worldToCamera * SIMD4(point, 1)
            guard camera.z > 0.15 else { return nil }
            let x = (camera.x / camera.z * intrinsics.x + intrinsics.z).rounded()
            let y = (camera.y / camera.z * intrinsics.y + intrinsics.w).rounded()
            let lastX = Float(width - 1), lastY = Float(height - 1)
            guard x >= 1, y >= 1, x < lastX, y < lastY else { return nil }
            return (Int(y) * width + Int(x), camera.z)
        }
    }

    private func fuse() throws -> PointCloud {
        try Task.checkCancellation()
        let prepared = Self.parallelMap(views) { PreparedView($0) }
        let neighborLists = Self.neighborIndices(in: views, limit: 12)
        try Task.checkCancellation()

        let perView = Self.parallelMap(Array(views.indices)) { index -> [(pixel: Int, agreed: Float)] in
            let view = prepared[index]
            let neighbors = neighborLists[index].map { prepared[$0] }
            let size = view.size
            let width = size.width, height = size.height
            var accepted: [(pixel: Int, agreed: Float)] = []
            accepted.reserveCapacity((width / 2) * (height / 2) / 2)
            for row in stride(from: 1, to: height, by: 2) {
                let rowBase = row * width
                for column in stride(from: 1, to: width, by: 2) {
                    let pixel = rowBase + column
                    let distance = view.depth[pixel]
                    guard distance > 0, view.edge[pixel] == 0,
                          let agreed = Self.consensusDepth(of: pixel, at: distance, in: view, neighbors) else { continue }
                    accepted.append((pixel, agreed))
                }
            }
            return accepted
        }
        try Task.checkCancellation()

        var cells: [Cell: Voxel] = [:]
        cells.reserveCapacity(perView.reduce(0) { $0 + $1.count } / 4)
        for (index, accepted) in perView.enumerated() {
            let view = views[index]
            let voxelSize: Float = view.size.pixelCount > ModelInput.previewSize.pixelCount ? 0.007 : 0.012
            for (pixel, agreed) in accepted {
                Self.add(view, pixel, agreed, voxelSize: voxelSize, to: &cells)
            }
        }
        return try PointCloud(points: cells.values.map(\.point))
    }

    /// Fuses the registered estimates into a consensus-filtered mesh with best-view vertex colors. Call after `refine()`.
    /// With `.automatic`, Metal integrates the TSDF when available and the CPU handles fallback.
    /// Pass depth refinement options to smooth depth within surfaces and downweight grazing views.
    public func mesh(
        voxelSize: Float? = nil, backend: TSDFBackend = .automatic, depthRefinement: DepthRefinementOptions? = nil
    ) throws -> Mesh {
        try meshWithTiming(voxelSize: voxelSize, backend: backend, depthRefinement: depthRefinement).mesh
    }

    /// Measures the optional depth pass separately from consensus filtering and meshing for replay.
    package func meshWithTiming(
        voxelSize: Float?, backend: TSDFBackend = .automatic, depthRefinement: DepthRefinementOptions?
    ) throws -> (mesh: Mesh, depthRefinementTime: Duration?) {
        let filtered = views.count >= 3 ? try consensusFilteredDepths() : nil
        guard let depthRefinement else {
            return (try mesh(voxelSize: voxelSize, backend: backend, filteredDepths: filtered), nil)
        }

        try Task.checkCancellation()
        let estimates = views
        let started = ContinuousClock.now
        let refined = Self.parallelMap(Array(estimates.indices)) { index -> (depth: [Float], grazing: [Float]) in
            let view = estimates[index]
            let input = filtered?[index] ?? TSDFVolume.filteredDepth(of: view)
            let depth = DepthRefiner.refine(depth: input, rgb: view.depth.rgb, size: view.size, options: depthRefinement)
            let grazing = depthRefinement.grazingAngleWeighting
                ? DepthRefiner.grazingWeights(depth: depth, size: view.size, intrinsics: view.frame.intrinsics)
                : []
            return (depth, grazing)
        }
        let elapsed = started.duration(to: .now)
        try Task.checkCancellation()
        let result = try mesh(
            voxelSize: voxelSize, backend: backend, filteredDepths: refined.map(\.depth),
            grazingWeights: depthRefinement.grazingAngleWeighting ? refined.map(\.grazing) : nil
        )
        return (result, elapsed)
    }

    /// Produces a per-view metric depth map filtered by multi-view consensus (0 where invalid,
    /// on a depth edge, or outvoted by neighboring views), for clean final TSDF meshing.
    func consensusFilteredDepths() throws -> [[Float]] {
        if let cachedConsensusDepths { return cachedConsensusDepths }
        try Task.checkCancellation()
        let prepared = Self.parallelMap(views) { PreparedView($0) }
        let neighborLists = Self.neighborIndices(in: views, limit: 12)
        try Task.checkCancellation()

        let result = Self.parallelMap(Array(views.indices)) { index -> [Float] in
            let view = prepared[index]
            let neighbors = neighborLists[index].map { prepared[$0] }
            let size = view.size
            let width = size.width, height = size.height
            var filtered = [Float](repeating: 0, count: size.pixelCount)
            for row in stride(from: 1, to: height - 1, by: 2) {
                let rowBase = row * width
                for column in stride(from: 1, to: width - 1, by: 2) {
                    let pixel = rowBase + column
                    let distance = view.depth[pixel]
                    guard distance > 0, view.edge[pixel] == 0,
                          let agreed = Self.consensusDepth(of: pixel, at: distance, in: view, neighbors) else { continue }
                    // Populate the 2x2 neighborhood using the consensus-validated surface.
                    filtered[pixel] = agreed
                    let right = pixel + 1
                    if column + 1 < width - 1, view.depth[right] > 0, view.edge[right] == 0 {
                        filtered[right] = view.depth[right] + (agreed - distance)
                    }
                    let below = pixel + width
                    if row + 1 < height - 1, view.depth[below] > 0, view.edge[below] == 0 {
                        filtered[below] = view.depth[below] + (agreed - distance)
                    }
                    let diag = below + 1
                    if row + 1 < height - 1, column + 1 < width - 1, view.depth[diag] > 0, view.edge[diag] == 0 {
                        filtered[diag] = view.depth[diag] + (agreed - distance)
                    }
                }
            }
            return filtered
        }
        cachedConsensusDepths = result
        return result
    }

    private static func add(
        _ view: DepthEstimate, _ pixel: Int, _ distance: Float, voxelSize: Float, to cells: inout [Cell: Voxel]
    ) {
        let point = view.position(of: pixel, distance: distance)
        guard let cell = Cell(point, size: voxelSize) else { return }
        let rgb = SIMD3(Float(view.depth.rgb[pixel * 4]), Float(view.depth.rgb[pixel * 4 + 1]), Float(view.depth.rgb[pixel * 4 + 2]))
        cells[cell, default: Voxel()].add(point, rgb: rgb, weight: min(view.depth.confidence[pixel], 8))
    }

    /// Averages the depths of estimates that see the same surface. Returns nil
    /// when they outvote this one. Surfaces seen only once are kept.
    private static func consensusDepth(
        of pixel: Int, at distance: Float, in view: PreparedView, _ neighbors: [PreparedView]
    ) -> Float? {
        let point = view.position(of: pixel, distance: distance)
        let tolerance = max(0.03, distance * 0.07)
        var total = distance, weight: Float = 1
        var agreements = 0, conflicts = 0
        for other in neighbors {
            guard let (target, expected) = other.project(point) else { continue }
            let seen = other.highConfDepth[target]
            guard seen > 0 else { continue }
            // Compare along this view’s rays, at the pixel where the other surface really lands.
            let surface = other.position(of: target, distance: seen)
            guard let (back, implied) = view.project(surface) else { continue }
            let own = view.depth[back]
            guard own > 0 else { continue }
            if abs(implied - own) <= tolerance, abs(seen - expected) <= tolerance {
                total += distance + implied - own
                weight += 1
                agreements += 1
            } else if view.edge[back] == 0, seen > expected + tolerance || own > implied + tolerance {
                // One estimate sees straight through the other’s surface. Being
                // hidden behind a nearer object does not count.
                conflicts += 1
            }
        }
        return conflicts >= 2 && conflicts > agreements ? nil : total / weight
    }

    static func parallelMap<Input: Sendable, Output: Sendable>(
        _ inputs: [Input],
        _ body: @Sendable (Input) -> Output
    ) -> [Output] {
        guard inputs.count > 1 else { return inputs.map(body) }
        var outputs = [Output?](repeating: nil, count: inputs.count)
        outputs.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let destination = buffer
            DispatchQueue.concurrentPerform(iterations: inputs.count) { index in
                destination[index] = body(inputs[index])
            }
        }
        return outputs.map { $0! }
    }
}

extension ScanFusion {
    func applyLoopClosure(_ poses: [simd_float4x4], to trajectory: [DepthEstimate]) {
        let ids = trajectory.map(\.frame.id)
        let optimized = Dictionary(uniqueKeysWithValues: zip(ids, poses))
        let corrections = zip(trajectory, poses).map { $1 * $0.image.worldToCamera }
        images = images.mapValues { image in
            let id = image.frame.id
            if let transform = optimized[id] { return image.replacingTransform(transform) }
            // Keep deferred frames in the corrected neighborhood for refine().
            let nearest = ids.indices.min {
                abs(Double(ids[$0]) - Double(id)) < abs(Double(ids[$1]) - Double(id))
            }
            guard let nearest else { return image }
            return image.replacingTransform(corrections[nearest] * image.frame.transform)
        }

        func updated(_ view: DepthEstimate) -> DepthEstimate {
            guard let image = images[view.frame.id] else { return view }
            // The old anchors were triangulated under the previous trajectory.
            return DepthEstimate(image: image, depth: view.depth, window: view.window,
                                 correction: view.correction, anchors: [], isAnchored: view.isAnchored)
        }
        views = views.map(updated)
        deferred = deferred.map { $0.map(updated) }
        live = nil
    }
}
