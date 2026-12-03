import Dispatch
import Metal
import OSLog
import simd

/// Which TSDF integrator `ScanFusion.mesh(voxelSize:backend:depthRefinement:)` uses.
public enum TSDFBackend: Sendable {
    /// Metal compute when a GPU is available, otherwise the CPU.
    case automatic
    /// Always the CPU `TSDFVolume`, for comparison and as the reference.
    case cpu

    /// Whether GPU TSDF integration can run on this device.
    public static var isMetalAvailable: Bool { MetalTSDFIntegrator.isAvailable }
}

/// Integrates depth estimates into a sparse TSDF with a Metal compute kernel.
///
/// The GPU reproduces `TSDFVolume.integrate` exactly: the same blocks are allocated
/// (the truncation band around every second depth pixel of each view), each voxel
/// is updated by the same views in the same order with the same weights and
/// surface-band colors, and blocks that no view changed are dropped. One thread owns
/// one voxel and loops over the views that touched its block, so there are no
/// atomics and the result is deterministic. Surfaces are then extracted by the
/// shared surface nets code directly from the unified-memory buffer.
final class MetalTSDFIntegrator: Sendable {
    /// The shared integrator, or nil when Metal or the kernel is unavailable.
    static let shared: MetalTSDFIntegrator? = {
        do {
            return try MetalTSDFIntegrator()
        } catch {
            Logger(subsystem: "LingBotMap", category: "fusion")
                .notice("Metal TSDF unavailable, using the CPU: \(String(describing: error), privacy: .public)")
            return nil
        }
    }()

    /// Whether GPU TSDF integration can run on this device.
    static var isAvailable: Bool { shared != nil }

    /// Compiles the kernel in the background, so the first mesh doesn't wait for it.
    static func warmUp() {
        Task.detached(priority: .utility) { _ = shared }
    }

    enum SetupError: Error {
        case noDevice
        case noQueue
        case incompatibleVoxelLayout
    }

    private let device: any MTLDevice
    private let queue: any MTLCommandQueue
    private let pipeline: any MTLComputePipelineState
    /// View data uploaded per command buffer. Bounds memory on long, high-resolution scans.
    private let maxChunkBytes: Int
    private let logger = Logger(subsystem: "LingBotMap", category: "fusion")

    /// - Parameter maxChunkBytes: View data (depth, weight, and color) uploaded per command buffer.
    init(maxChunkBytes: Int = 64 << 20) throws {
        // The kernel writes `TSDFVolume.Voxel` in place, so both layouts must agree.
        guard MemoryLayout<TSDFVolume.Voxel>.stride == 48,
              MemoryLayout<TSDFVolume.Voxel>.offset(of: \.weight) == 4,
              MemoryLayout<TSDFVolume.Voxel>.offset(of: \.color) == 16,
              MemoryLayout<TSDFVolume.Voxel>.offset(of: \.colorWeight) == 32,
              MemoryLayout<GPUView>.stride == 144
        else { throw SetupError.incompatibleVoxelLayout }
        guard let device = MTLCreateSystemDefaultDevice() else { throw SetupError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw SetupError.noQueue }
        let options = MTLCompileOptions()
        // Match the CPU's IEEE arithmetic instead of fast approximations.
        options.mathMode = .safe
        let library = try device.makeLibrary(source: tsdfShaders, options: options)
        guard let function = library.makeFunction(name: "tsdf_integrate") else { throw SetupError.noDevice }
        self.device = device
        self.queue = queue
        self.maxChunkBytes = maxChunkBytes
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    /// Mirrors the kernel's `TSDFView`.
    struct GPUView {
        var worldToCamera: simd_float4x4
        var stepX: SIMD4<Float>
        var stepY: SIMD4<Float>
        var stepZ: SIMD4<Float>
        var intrinsics: SIMD4<Float>
        var pixelOffset: UInt32
        var width: UInt32
        var lastX: Float
        var lastY: Float
    }

    /// Mirrors the kernel's `TSDFUniforms`.
    struct Uniforms {
        var truncation: Float
        var invTruncation: Float
        var maxWeight: Float
        var padding: UInt32 = 0
    }

    /// Fuses the views like `TSDFVolume.integrate(_:step:precomputedDepth:grazingWeights:)` in order, on the GPU.
    /// Returns nil when the GPU cannot run it, so callers can fall back to the CPU.
    func integrate(
        _ views: [DepthEstimate], precomputedDepths: [[Float]]? = nil, grazingWeights: [[Float]]? = nil,
        voxelSize: Float, truncationVoxels: Float = 4, step: Int = 2
    ) throws -> MetalTSDFVolume? {
        let truncation = voxelSize * truncationVoxels
        let blockSize = voxelSize * Float(TSDFVolume.blockSide)
        let blockVolume = TSDFVolume.blockVolume

        // Depth maps and the blocks each view touches, exactly as on the CPU.
        let prepared = ScanFusion.parallelMap(Array(views.indices)) { index -> (depth: [Float], touched: Set<SIMD3<Int32>>) in
            let view = views[index]
            let count = view.size.pixelCount
            let depth = precomputedDepths.flatMap { $0[index].count == count ? $0[index] : nil }
                ?? TSDFVolume.filteredDepth(of: view)
            return (depth, TSDFVolume.touchedBlocks(of: view, depth: depth, step: step, voxelSize: voxelSize,
                                                    truncation: truncation))
        }
        try Task.checkCancellation()

        // One slot per block, in first-touched order.
        var slots: [SIMD3<Int32>: UInt32] = [:]
        var keys: [SIMD3<Int32>] = []
        var viewBlocks: [[UInt32]] = []
        viewBlocks.reserveCapacity(views.count)
        for (_, touched) in prepared {
            var list: [UInt32] = []
            list.reserveCapacity(touched.count)
            for key in touched {
                if let slot = slots[key] {
                    list.append(slot)
                } else {
                    let slot = UInt32(keys.count)
                    slots[key] = slot
                    keys.append(key)
                    list.append(slot)
                }
            }
            viewBlocks.append(list)
        }
        let blockCount = keys.count
        guard blockCount > 0 else {
            return MetalTSDFVolume(voxelSize: voxelSize, truncationVoxels: truncationVoxels, buffer: nil, keys: [], slots: [:])
        }

        let voxelBytes = blockCount * blockVolume * MemoryLayout<TSDFVolume.Voxel>.stride
        guard voxelBytes <= device.maxBufferLength,
              let voxelBuffer = device.makeBuffer(length: voxelBytes, options: .storageModeShared),
              let changedBuffer = device.makeBuffer(length: blockCount, options: .storageModeShared)
        else {
            logger.notice("Metal TSDF: \(voxelBytes >> 20, privacy: .public) MB of voxels do not fit, using the CPU")
            return nil
        }
        changedBuffer.contents().initializeMemory(as: UInt8.self, repeating: 0, count: blockCount)
        // Block origins are computed here so they round exactly like the CPU's.
        let originBuffer = device.makeBuffer(length: blockCount * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)
        guard let originBuffer else { return nil }
        let origins = originBuffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: blockCount)
        for (slot, key) in keys.enumerated() {
            let origin = SIMD3<Float>(key) * blockSize + voxelSize / 2
            origins[slot] = SIMD4(origin, 0)
        }

        // Upload views in chunks; command buffers run in order, so voxels see views in scan order.
        var chunks: [Range<Int>] = []
        var start = 0, bytes = 0
        for index in views.indices {
            let viewBytes = views[index].size.pixelCount * 12
            if index > start, bytes + viewBytes > maxChunkBytes {
                chunks.append(start..<index)
                start = index
                bytes = 0
            }
            bytes += viewBytes
        }
        if start < views.count { chunks.append(start..<views.count) }

        let depths = prepared.map(\.depth)
        let uniforms = Uniforms(truncation: truncation, invTruncation: 1 / truncation, maxWeight: TSDFVolume.maxWeight)
        var inFlight: [any MTLCommandBuffer] = []
        var scratch = ChunkScratch(blockCount: blockCount)
        func finish(_ commandBuffer: any MTLCommandBuffer) -> Bool {
            commandBuffer.waitUntilCompleted()
            guard commandBuffer.status == .completed else {
                logger.error("Metal TSDF failed, using the CPU: \(String(describing: commandBuffer.error), privacy: .public)")
                return false
            }
            return true
        }
        for chunk in chunks {
            try Task.checkCancellation()
            // Keep at most two chunks of view data alive.
            if inFlight.count >= 2, !finish(inFlight.removeFirst()) { return nil }
            guard let commandBuffer = makeChunk(
                chunk, views: views, depths: depths, grazingWeights: grazingWeights, viewBlocks: viewBlocks, scratch: &scratch,
                uniforms: uniforms, voxelSize: voxelSize, buffers: (voxelBuffer, changedBuffer, originBuffer)
            ) else { return nil }
            commandBuffer.commit()
            inFlight.append(commandBuffer)
        }
        for commandBuffer in inFlight where !finish(commandBuffer) { return nil }

        // Like the CPU, keep only blocks that at least one view changed.
        let changed = changedBuffer.contents().bindMemory(to: UInt8.self, capacity: blockCount)
        var kept: [SIMD3<Int32>] = []
        var keptSlots: [SIMD3<Int32>: Int] = [:]
        kept.reserveCapacity(blockCount)
        keptSlots.reserveCapacity(blockCount)
        for (slot, key) in keys.enumerated() where changed[slot] != 0 {
            kept.append(key)
            keptSlots[key] = slot
        }
        // Sorted, so the vertex order does not depend on hash seeds.
        kept.sort { ($0.z, $0.y, $0.x) < ($1.z, $1.y, $1.x) }
        return MetalTSDFVolume(voxelSize: voxelSize, truncationVoxels: truncationVoxels, buffer: voxelBuffer,
                               keys: kept, slots: keptSlots)
    }

    /// Per-block bookkeeping reused across chunks.
    private struct ChunkScratch {
        var counts: [UInt32]
        var activeSlot: [UInt32]
        /// Whether a block was already initialized by an earlier chunk.
        var seen: [Bool]

        init(blockCount: Int) {
            counts = [UInt32](repeating: 0, count: blockCount)
            activeSlot = [UInt32](repeating: .max, count: blockCount)
            seen = [Bool](repeating: false, count: blockCount)
        }
    }

    /// The kernel starts a block flagged with this bit from empty voxels.
    private static let freshBlock: UInt32 = 1 << 31

    /// Uploads one chunk of views with the per-block view lists, and encodes its kernel dispatch.
    private func makeChunk(
        _ chunk: Range<Int>, views: [DepthEstimate], depths: [[Float]], grazingWeights: [[Float]]?, viewBlocks: [[UInt32]],
        scratch: inout ChunkScratch, uniforms: Uniforms, voxelSize: Float,
        buffers: (voxels: any MTLBuffer, changed: any MTLBuffer, origins: any MTLBuffer)
    ) -> (any MTLCommandBuffer)? {
        // Per-block lists of the chunk's views that touch it, in view order (compressed rows).
        var active: [UInt32] = []
        for index in chunk {
            for slot in viewBlocks[index] {
                if scratch.counts[Int(slot)] == 0 { active.append(slot) }
                scratch.counts[Int(slot)] += 1
            }
        }
        guard !active.isEmpty else {
            return queue.makeCommandBuffer()
        }
        var starts = [UInt32](repeating: 0, count: active.count + 1)
        for (position, slot) in active.enumerated() {
            scratch.activeSlot[Int(slot)] = UInt32(position)
            starts[position + 1] = starts[position] + scratch.counts[Int(slot)]
        }
        var cursor = Array(starts.dropLast())
        var lists = [UInt32](repeating: 0, count: Int(starts[active.count]))
        for (local, index) in chunk.enumerated() {
            for slot in viewBlocks[index] {
                let position = Int(scratch.activeSlot[Int(slot)])
                lists[Int(cursor[position])] = UInt32(local)
                cursor[position] += 1
            }
        }
        for (position, slot) in active.enumerated() {
            scratch.counts[Int(slot)] = 0
            scratch.activeSlot[Int(slot)] = .max
            if !scratch.seen[Int(slot)] {
                scratch.seen[Int(slot)] = true
                active[position] |= Self.freshBlock
            }
        }

        // View parameters and pixel data: depth, weight, and RGBA per pixel.
        var gpuViews: [GPUView] = []
        var offsets: [Int] = []
        var pixels = 0
        for index in chunk {
            let view = views[index]
            let worldToCamera = view.image.worldToCamera
            offsets.append(pixels)
            gpuViews.append(GPUView(
                worldToCamera: worldToCamera,
                stepX: worldToCamera * SIMD4(voxelSize, 0, 0, 0),
                stepY: worldToCamera * SIMD4(0, voxelSize, 0, 0),
                stepZ: worldToCamera * SIMD4(0, 0, voxelSize, 0),
                intrinsics: view.frame.intrinsics, pixelOffset: UInt32(pixels), width: UInt32(view.size.width),
                lastX: Float(view.size.width - 1), lastY: Float(view.size.height - 1)
            ))
            pixels += view.size.pixelCount
        }
        let pixelCount = max(pixels, 1)
        guard let depthBuffer = device.makeBuffer(length: pixelCount * 4, options: .storageModeShared),
              let weightBuffer = device.makeBuffer(length: pixelCount * 4, options: .storageModeShared),
              let rgbBuffer = device.makeBuffer(length: pixelCount * 4, options: .storageModeShared),
              let viewBuffer = device.makeBuffer(bytes: gpuViews, length: gpuViews.count * MemoryLayout<GPUView>.stride,
                                                 options: .storageModeShared),
              let activeBuffer = device.makeBuffer(bytes: active, length: active.count * 4, options: .storageModeShared),
              let startBuffer = device.makeBuffer(bytes: starts, length: starts.count * 4, options: .storageModeShared),
              let listBuffer = device.makeBuffer(bytes: lists, length: max(lists.count, 1) * 4, options: .storageModeShared)
        else { return nil }
        nonisolated(unsafe) let depthOut = depthBuffer.contents().bindMemory(to: Float.self, capacity: pixelCount)
        nonisolated(unsafe) let weightOut = weightBuffer.contents().bindMemory(to: Float.self, capacity: pixelCount)
        nonisolated(unsafe) let rgbOut = rgbBuffer.contents().bindMemory(to: UInt8.self, capacity: pixelCount * 4)
        let chunkViews = Array(chunk)
        let pixelOffsets = offsets
        DispatchQueue.concurrentPerform(iterations: chunkViews.count) { local in
            let index = chunkViews[local]
            let view = views[index]
            let count = view.size.pixelCount
            let offset = pixelOffsets[local]
            let confidence = view.depth.confidence
            let incidence = grazingWeights?[index]
            depths[index].withUnsafeBufferPointer { depth in
                for pixel in 0..<count {
                    let measured = depth[pixel]
                    depthOut[offset + pixel] = measured
                    // Farther and less confident depth counts less, as in `TSDFVolume.integrate`.
                    let baseWeight = measured > 0 ? min(confidence[pixel], 8) / max(measured, 0.5) : 0
                    weightOut[offset + pixel] = incidence.map { baseWeight * $0[pixel] } ?? baseWeight
                }
            }
            view.depth.rgb.withUnsafeBufferPointer { rgb in
                let copied = min(rgb.count, count * 4)
                if copied > 0, let base = rgb.baseAddress {
                    (rgbOut + offset * 4).update(from: base, count: copied)
                }
                if copied < count * 4 { (rgbOut + offset * 4 + copied).update(repeating: 0, count: count * 4 - copied) }
            }
        }

        guard let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return nil }
        var uniforms = uniforms
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffers.voxels, offset: 0, index: 0)
        encoder.setBuffer(buffers.changed, offset: 0, index: 1)
        encoder.setBuffer(buffers.origins, offset: 0, index: 2)
        encoder.setBuffer(activeBuffer, offset: 0, index: 3)
        encoder.setBuffer(startBuffer, offset: 0, index: 4)
        encoder.setBuffer(listBuffer, offset: 0, index: 5)
        encoder.setBuffer(viewBuffer, offset: 0, index: 6)
        encoder.setBuffer(depthBuffer, offset: 0, index: 7)
        encoder.setBuffer(weightBuffer, offset: 0, index: 8)
        encoder.setBuffer(rgbBuffer, offset: 0, index: 9)
        encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 10)
        // One threadgroup per block when possible, so its threads share one view list.
        let blockVolume = TSDFVolume.blockVolume
        var width = min(blockVolume, pipeline.maxTotalThreadsPerThreadgroup)
        while blockVolume % width != 0 { width -= 1 }
        encoder.dispatchThreadgroups(
            MTLSize(width: active.count * (blockVolume / width), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1)
        )
        encoder.endEncoding()
        return commandBuffer
    }
}

/// A TSDF fused on the GPU, read in place from unified memory.
struct MetalTSDFVolume {
    let voxelSize: Float
    let truncationVoxels: Float
    fileprivate let buffer: (any MTLBuffer)?
    /// Blocks that at least one view changed, sorted by z, y, then x.
    let keys: [SIMD3<Int32>]
    fileprivate let slots: [SIMD3<Int32>: Int]

    var blockCount: Int { keys.count }

    /// Calls the body with a block's 8³ voxels, without copying them.
    func withBlock(_ key: SIMD3<Int32>, _ body: (UnsafeBufferPointer<TSDFVolume.Voxel>) -> Void) {
        guard let buffer, let slot = slots[key] else { return }
        let volume = TSDFVolume.blockVolume
        let voxels = buffer.contents().assumingMemoryBound(to: TSDFVolume.Voxel.self)
        body(UnsafeBufferPointer(start: voxels + slot * volume, count: volume))
    }

    /// Extracts the surface with the same surface nets as `TSDFVolume.mesh(minimumWeight:)`.
    func mesh(minimumWeight: Float = 0.3) -> Mesh {
        // The GPU finished writing before `integrate` returned, so extraction threads only read the buffer.
        nonisolated(unsafe) let volume = self
        return TSDFVolume.surfaceNets(keys: keys, voxelSize: voxelSize, minimumWeight: minimumWeight) { key, body in
            volume.withBlock(key, body)
        }
    }

    /// Copies the blocks into a CPU volume, for inspection and comparison.
    func cpuVolume() -> TSDFVolume {
        var blocks: [SIMD3<Int32>: [TSDFVolume.Voxel]] = [:]
        blocks.reserveCapacity(keys.count)
        for key in keys {
            withBlock(key) { blocks[key] = Array($0) }
        }
        return TSDFVolume(voxelSize: voxelSize, truncationVoxels: truncationVoxels, blocks: blocks)
    }
}

/// Compiled at runtime, so the package needs no Metal build step.
private let tsdfShaders = """
#include <metal_stdlib>
using namespace metal;

// Round like the CPU: no fused multiply-adds except where simd_mul uses them.
#pragma clang fp contract(off)

// Same layout as TSDFVolume.Voxel: 0 distance, 4 weight, 16 color, 32 colorWeight; 48-byte stride.
struct Voxel {
    float distance;
    float weight;
    float3 color;
    float colorWeight;
};

struct TSDFView {
    float4x4 worldToCamera;
    float4 stepX;
    float4 stepY;
    float4 stepZ;
    float4 intrinsics;
    uint pixelOffset;
    uint width;
    float lastX;
    float lastY;
};

struct TSDFUniforms {
    float truncation;
    float invTruncation;
    float maxWeight;
    uint padding;
};

// One thread per voxel of an active block. It applies the block's views in scan order
// with the same arithmetic as TSDFVolume.integrate, so no two threads share a voxel.
kernel void tsdf_integrate(
    device Voxel *voxels [[buffer(0)]],
    device uchar *changed [[buffer(1)]],
    const device float4 *origins [[buffer(2)]],
    const device uint *activeBlocks [[buffer(3)]],
    const device uint *viewStarts [[buffer(4)]],
    const device uint *viewLists [[buffer(5)]],
    const device TSDFView *views [[buffer(6)]],
    const device float *depth [[buffer(7)]],
    const device float *weights [[buffer(8)]],
    const device uchar4 *rgb [[buffer(9)]],
    constant TSDFUniforms &uniforms [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint active = gid / 512;
    uint local = gid % 512;
    uint entryBlock = activeBlocks[active];
    uint block = entryBlock & 0x7fffffffu;
    bool fresh = (entryBlock & 0x80000000u) != 0;
    uint x = local & 7, y = (local >> 3) & 7, z = local >> 6;
    uint index = block * 512 + local;

    Voxel voxel;
    if (fresh) {
        voxel.distance = 1;
        voxel.weight = 0;
        voxel.color = float3(0);
        voxel.colorWeight = 0;
    } else {
        voxel = voxels[index];
    }
    float3 origin = origins[block].xyz;
    bool didChange = false;
    float truncation = uniforms.truncation;
    float invTruncation = uniforms.invTruncation;

    for (uint entry = viewStarts[active]; entry < viewStarts[active + 1]; ++entry) {
        const device TSDFView &view = views[viewLists[entry]];
        // simd_mul(matrix, vector) on the CPU: one multiply, then fused multiply-adds.
        float4 base = view.worldToCamera[0] * origin.x;
        base = fma(view.worldToCamera[1], float4(origin.y), base);
        base = fma(view.worldToCamera[2], float4(origin.z), base);
        base = base + view.worldToCamera[3];
        float4 camera = base + float(z) * view.stepZ;
        camera = camera + float(y) * view.stepY;
        for (uint step = 0; step < x; ++step) camera += view.stepX;

        if (!(camera.z > 0.1f)) continue;
        float invZ = precise::divide(1.0f, camera.z);
        float px = round(camera.x * invZ * view.intrinsics.x + view.intrinsics.z);
        float py = round(camera.y * invZ * view.intrinsics.y + view.intrinsics.w);
        if (!(px >= 1 && py >= 1 && px < view.lastX && py < view.lastY)) continue;
        uint pixel = view.pixelOffset + uint(py) * view.width + uint(px);
        float measured = depth[pixel];
        if (!(measured > 0)) continue;
        float signedDistance = measured - camera.z;
        if (!(signedDistance > -truncation)) continue;
        float value = min(1.0f, signedDistance * invTruncation);
        float weight = weights[pixel];
        float oldWeight = voxel.weight;
        float total = oldWeight + weight;
        voxel.distance = precise::divide(voxel.distance * oldWeight + value * weight, total);
        voxel.weight = min(total, uniforms.maxWeight);
        // Only the surface band takes color, so empty-space rays don't smear it.
        if (signedDistance < truncation) {
            float proximity = max(0.1f, 1 - abs(signedDistance) * invTruncation);
            float colorWeight = precise::divide(weight * proximity, max(measured, 0.5f));
            float oldColorWeight = voxel.colorWeight;
            float totalColor = oldColorWeight + colorWeight;
            float3 color = float3(rgb[pixel].xyz);
            voxel.color = precise::divide(voxel.color * oldColorWeight + color * colorWeight, float3(totalColor));
            voxel.colorWeight = min(totalColor, uniforms.maxWeight);
        }
        didChange = true;
    }
    if (fresh || didChange) voxels[index] = voxel;
    if (didChange) changed[block] = 1;
}
"""
