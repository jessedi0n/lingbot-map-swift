import CoreML
import Foundation
import LingBotMapCore
import os
import simd

/// Shared Core ML tensor conversion, pose/depth validation, and memory helpers
/// used by both `ReconstructionEngine` and `StreamingReconstructionEngine`.
enum CoreMLInferenceHelpers {
    static func imageTensor(_ frames: [[UInt8]], side: Int) throws -> MLMultiArray {
        let n = NSNumber(value: side)
        let tensor = try MLMultiArray(shape: [NSNumber(value: frames.count), 3, n, n], dataType: .float32)
        let inv255: Float = 1 / 255
        let pixelCount = side * side
        tensor.withUnsafeMutableBufferPointer(ofType: Float.self) { values, strides in
            let s0 = strides[0], s1 = strides[1], s2 = strides[2], s3 = strides[3]
            if let dst = values.baseAddress, s3 == 1, s2 == side {
                for (frameIndex, rgba) in frames.enumerated() {
                    let base = dst.advanced(by: frameIndex * s0)
                    let rDst = base
                    let gDst = base.advanced(by: s1)
                    let bDst = base.advanced(by: s1 * 2)
                    rgba.withUnsafeBufferPointer { src in
                        for pixel in 0..<pixelCount {
                            let offset = pixel * 4
                            rDst[pixel] = Float(src[offset]) * inv255
                            gDst[pixel] = Float(src[offset + 1]) * inv255
                            bDst[pixel] = Float(src[offset + 2]) * inv255
                        }
                    }
                }
            } else {
                for (frameIndex, rgba) in frames.enumerated() {
                    rgba.withUnsafeBufferPointer { src in
                        let frameBase = frameIndex * s0
                        for row in 0..<side {
                            let rowBase = frameBase + row * s2
                            for column in 0..<side {
                                let pixel = (row * side + column) * 4
                                let output = rowBase + column * s3
                                values[output] = Float(src[pixel]) * inv255
                                values[output + s1] = Float(src[pixel + 1]) * inv255
                                values[output + s1 * 2] = Float(src[pixel + 2]) * inv255
                            }
                        }
                    }
                }
            }
        }
        return tensor
    }

    static func observation(
        for frame: [UInt8],
        side: Int,
        poseCount: Int,
        poseIndex: Int,
        depth: MLMultiArray,
        confidence: MLMultiArray,
        pose: MLMultiArray?,
        modelLabel: String
    ) throws -> DepthObservation {
        guard depth.shape.map(\.intValue) == [1, 1, side, side, 1],
              confidence.shape.map(\.intValue) == [1, 1, side, side],
              depth.dataType == .float32, confidence.dataType == .float32 else {
            throw ReconstructionError.incompatibleModel(modelLabel)
        }
        let translation: SIMD3<Float>
        let rotation: simd_quatf
        let fieldOfView: SIMD2<Float>
        if let pose {
            guard pose.shape.map(\.intValue) == [1, poseCount, 9] else {
                throw ReconstructionError.incompatibleModel(modelLabel)
            }
            let values = (0..<9).map { pose[[0, NSNumber(value: poseIndex), NSNumber(value: $0)]].floatValue }
            guard values.allSatisfy(\.isFinite), (0.01..<3.13).contains(values[7]), (0.01..<3.13).contains(values[8]) else {
                throw ReconstructionError.invalidGeometry
            }
            let q = simd_quatf(ix: values[3], iy: values[4], iz: values[5], r: values[6])
            guard q.length > 0.0001 else { throw ReconstructionError.invalidGeometry }
            translation = SIMD3(values[0], values[1], values[2])
            rotation = q.normalized
            fieldOfView = SIMD2(values[8], values[7])
        } else {
            translation = .zero
            rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            fieldOfView = .zero
        }
        let depthValues = depthPixels(depth, side: side)
        let confidenceValues = depthPixels(confidence, side: side)
        if pose == nil {
            var validCount = 0
            for (d, c) in zip(depthValues, confidenceValues) {
                guard d.isFinite, c.isFinite else { throw ReconstructionError.invalidGeometry }
                if d > 0.01, c > 0 { validCount += 1 }
            }
            guard validCount >= side else { throw ReconstructionError.invalidGeometry }
        }
        return DepthObservation(
            rgb: frame,
            side: side,
            depth: depthValues,
            confidence: confidenceValues,
            translation: translation,
            rotation: rotation,
            fieldOfView: fieldOfView
        )
    }

    static func depthPixels(_ array: MLMultiArray, side: Int) -> [Float] {
        let strides = array.strides.map(\.intValue)
        return array.withUnsafeBufferPointer(ofType: Float.self) { values in
            var pixels = [Float](repeating: 0, count: side * side)
            if let src = values.baseAddress, strides[3] == 1 {
                pixels.withUnsafeMutableBufferPointer { dst in
                    guard let dstBase = dst.baseAddress else { return }
                    if strides[2] == side {
                        dstBase.update(from: src, count: side * side)
                    } else {
                        for row in 0..<side {
                            dstBase.advanced(by: row * side).update(from: src.advanced(by: row * strides[2]), count: side)
                        }
                    }
                }
                return pixels
            }
            for row in 0..<side {
                for column in 0..<side {
                    pixels[row * side + column] = values[row * strides[2] + column * strides[3]]
                }
            }
            return pixels
        }
    }

    static func availableMemory() -> Int {
        #if os(iOS)
        os_proc_available_memory()
        #else
        Int(ProcessInfo.processInfo.physicalMemory / 2)
        #endif
    }
}
