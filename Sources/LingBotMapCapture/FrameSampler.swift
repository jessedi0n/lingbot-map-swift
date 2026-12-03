import CoreGraphics
import CoreImage
import CoreVideo
import LingBotMapCore

/// Converts camera frames to the square RGBA input of the model.
/// `CIContext` is thread-safe, so sampling calls can run concurrently across sizes.
public final class FrameSampler: @unchecked Sendable {
    private let context = CIContext(options: [.cacheIntermediates: false])

    public init() {}

    /// Center-crops `buffer` to a square, scales it to `side` × `side`, and turns it upright.
    @available(iOS 26.0, macOS 26.0, *)
    @concurrent
    public func sample(_ buffer: CVReadOnlyPixelBuffer, orientation: ImageOrientation = .upright, side target: Int = ModelInput.previewSide) async throws -> [UInt8] {
        try Task.checkCancellation()
        return try buffer.withUnsafeBuffer { pixelBuffer in
            let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
            switch format {
            case kCVPixelFormatType_420YpCbCr8BiPlanarFullRange:
                return try convertNV12(pixelBuffer, fullRange: true, orientation: orientation, target: target)
            case kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange:
                return try convertNV12(pixelBuffer, fullRange: false, orientation: orientation, target: target)
            default:
                return try convertWithCoreImage(pixelBuffer, orientation: orientation, target: target)
            }
        }
    }

    /// Center-crops `buffer` to a square, scales it to `side` × `side`, turns it upright, and
    /// encodes it as a compact HEIC/JPEG `KeyframeImage` for high-resolution texture baking.
    @available(iOS 26.0, macOS 26.0, *)
    @concurrent
    public func sampleKeyframe(
        _ buffer: CVReadOnlyPixelBuffer, frameID: Int, orientation: ImageOrientation = .upright,
        side target: Int = 1024, quality: Float = 0.85
    ) async throws -> KeyframeImage {
        let rgba = try await sample(buffer, orientation: orientation, side: target)
        return try KeyframeImage.encode(frameID: frameID, rgba: rgba, side: target, quality: quality)
    }

    /// Center-crops a `DepthFloat32` buffer to a square, resamples it with nearest-neighbor to
    /// `target` × `target`, turns it upright, and zeros invalid or low-confidence pixels.
    /// Used only for offline ground-truth capture.
    @available(iOS 26.0, macOS 26.0, *)
    @concurrent
    public func sampleDepth(
        _ depthBuffer: CVReadOnlyPixelBuffer,
        confidence confidenceBuffer: CVReadOnlyPixelBuffer? = nil,
        orientation: ImageOrientation = .upright,
        side target: Int = GroundTruthDepth.defaultSide,
        minimumConfidence: UInt8 = 1
    ) async throws -> [Float] {
        try Task.checkCancellation()
        guard target > 0 else { throw ReconstructionError.invalidFrame }
        return try depthBuffer.withUnsafeBuffer { depthPixelBuffer in
            guard CVPixelBufferGetPixelFormatType(depthPixelBuffer) == kCVPixelFormatType_DepthFloat32,
                  CVPixelBufferLockBaseAddress(depthPixelBuffer, .readOnly) == kCVReturnSuccess else {
                throw ReconstructionError.invalidFrame
            }
            defer { CVPixelBufferUnlockBaseAddress(depthPixelBuffer, .readOnly) }

            let width = CVPixelBufferGetWidth(depthPixelBuffer)
            let height = CVPixelBufferGetHeight(depthPixelBuffer)
            let side = min(width, height)
            guard side > 0,
                  let depthBase = CVPixelBufferGetBaseAddress(depthPixelBuffer) else {
                throw ReconstructionError.invalidFrame
            }
            let depthStride = CVPixelBufferGetBytesPerRow(depthPixelBuffer)
            let cropX = (width - side) / 2
            let cropY = (height - side) / 2

            func sample(confidenceBase: UnsafeMutableRawPointer?, confidenceStride: Int, confidenceWidth: Int, confidenceHeight: Int) -> [Float] {
                var result = [Float](repeating: 0, count: target * target)
                let useConfidence = confidenceBase != nil && confidenceWidth == width && confidenceHeight == height
                for row in 0..<target {
                    let srcY = cropY + min(side - 1, ((2 * row + 1) * side) / (2 * target))
                    let depthRow = depthBase.advanced(by: srcY * depthStride).assumingMemoryBound(to: Float.self)
                    let confRow = useConfidence
                        ? confidenceBase!.advanced(by: srcY * confidenceStride).assumingMemoryBound(to: UInt8.self)
                        : nil
                    for column in 0..<target {
                        let srcX = cropX + min(side - 1, ((2 * column + 1) * side) / (2 * target))
                        if let confRow, confRow[srcX] < minimumConfidence { continue }
                        let value = depthRow[srcX]
                        guard value.isFinite, value > 0 else { continue }
                        let pixel = orientation.pixel(x: column, y: row, last: target - 1)
                        result[pixel.y * target + pixel.x] = value
                    }
                }
                return result
            }

            guard let confidenceBuffer else {
                return sample(confidenceBase: nil, confidenceStride: 0, confidenceWidth: 0, confidenceHeight: 0)
            }
            return confidenceBuffer.withUnsafeBuffer { confPixelBuffer in
                guard CVPixelBufferGetPixelFormatType(confPixelBuffer) == kCVPixelFormatType_OneComponent8,
                      CVPixelBufferLockBaseAddress(confPixelBuffer, .readOnly) == kCVReturnSuccess else {
                    return sample(confidenceBase: nil, confidenceStride: 0, confidenceWidth: 0, confidenceHeight: 0)
                }
                defer { CVPixelBufferUnlockBaseAddress(confPixelBuffer, .readOnly) }
                return sample(
                    confidenceBase: CVPixelBufferGetBaseAddress(confPixelBuffer),
                    confidenceStride: CVPixelBufferGetBytesPerRow(confPixelBuffer),
                    confidenceWidth: CVPixelBufferGetWidth(confPixelBuffer),
                    confidenceHeight: CVPixelBufferGetHeight(confPixelBuffer)
                )
            }
        }
    }

    private func convertNV12(_ buffer: CVPixelBuffer, fullRange: Bool, orientation: ImageOrientation, target: Int) throws -> [UInt8] {
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else {
            throw ReconstructionError.invalidFrame
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        let width = CVPixelBufferGetWidthOfPlane(buffer, 0)
        let height = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let chromaWidth = CVPixelBufferGetWidthOfPlane(buffer, 1)
        let chromaHeight = CVPixelBufferGetHeightOfPlane(buffer, 1)
        guard width > 0, height > 0, chromaWidth > 0, chromaHeight > 0,
              let yPlane = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)?.assumingMemoryBound(to: UInt8.self),
              let uvPlane = CVPixelBufferGetBaseAddressOfPlane(buffer, 1)?.assumingMemoryBound(to: UInt8.self) else {
            throw ReconstructionError.invalidFrame
        }
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let uvStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let side = min(width, height)
        let cropX = (width - side) / 2
        let cropY = (height - side) / 2
        // Average every source pixel an output pixel covers. Point sampling aliases
        // fine texture, which the model and the triangulation read as detail.
        let edges = (0...target).map { $0 * side / target }
        let matrix = CVBufferCopyAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nil)
        let is601 = matrix.map { CFEqual($0, kCVImageBufferYCbCrMatrix_ITU_R_601_4) } ?? false
        let primaries = CVBufferCopyAttachment(buffer, kCVImageBufferColorPrimariesKey, nil)
        let isDisplayP3 = primaries.map { CFEqual($0, kCVImageBufferColorPrimaries_P3_D65) } ?? false
        let redCr: Float = is601 ? 1.402 : 1.5748
        let greenCb: Float = is601 ? 0.344136 : 0.187324
        let greenCr: Float = is601 ? 0.714136 : 0.468124
        let blueCb: Float = is601 ? 1.772 : 1.8556
        let yOffset: Float = fullRange ? 0 : 16
        let yScale: Float = fullRange ? 1 : 255 / 219
        let uvScale: Float = fullRange ? 1 : 255 / 224
        var rgba = [UInt8](repeating: 255, count: target * target * 4)

        for row in 0..<target {
            let top = cropY + edges[row]
            let bottom = max(cropY + edges[row + 1], top + 1)
            let chromaTop = min(top / 2, chromaHeight - 1)
            let chromaBottom = min(max((bottom + 1) / 2, chromaTop + 1), chromaHeight)
            for column in 0..<target {
                let left = cropX + edges[column]
                let right = max(cropX + edges[column + 1], left + 1)
                var lumaSum = 0
                for y in top..<bottom {
                    let line = yPlane + y * yStride
                    for x in left..<right { lumaSum += Int(line[x]) }
                }
                let chromaLeft = min(left / 2, chromaWidth - 1)
                let chromaRight = min(max((right + 1) / 2, chromaLeft + 1), chromaWidth)
                var cbSum = 0, crSum = 0
                for y in chromaTop..<chromaBottom {
                    let line = uvPlane + y * uvStride
                    for x in chromaLeft..<chromaRight {
                        cbSum += Int(line[2 * x])
                        crSum += Int(line[2 * x + 1])
                    }
                }
                let chromaCount = Float((chromaBottom - chromaTop) * (chromaRight - chromaLeft))
                let luma = (Float(lumaSum) / Float((bottom - top) * (right - left)) - yOffset) * yScale
                let cb = (Float(cbSum) / chromaCount - 128) * uvScale
                let cr = (Float(crSum) / chromaCount - 128) * uvScale
                let pixel = orientation.pixel(x: column, y: row, last: target - 1)
                let output = (pixel.y * target + pixel.x) * 4
                let r = luma + redCr * cr
                let g = luma - greenCb * cb - greenCr * cr
                let b = luma + blueCb * cb
                if isDisplayP3 {
                    let (sr, sg, sb) = Self.displayP3ToSRGB(r: r, g: g, b: b)
                    rgba[output] = sr
                    rgba[output + 1] = sg
                    rgba[output + 2] = sb
                } else {
                    rgba[output] = UInt8(clamping: Int(r.rounded()))
                    rgba[output + 1] = UInt8(clamping: Int(g.rounded()))
                    rgba[output + 2] = UInt8(clamping: Int(b.rounded()))
                }
            }
        }
        return rgba
    }

    private static let p3ToLinearLUT: [Float] = (0...255).map { i in
        let c = Float(i) / 255
        return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
    }

    private static let linearToSRGBLUT: [UInt8] = (0...4095).map { i in
        let c = Float(i) / 4095
        let encoded = c <= 0.0031308 ? 12.92 * c : 1.055 * pow(c, 1 / 2.4) - 0.055
        return UInt8(clamping: Int((encoded * 255).rounded()))
    }

    /// Converts an 8-bit Display P3 RGB triplet (0...255) into sRGB (0...255).
    static func displayP3ToSRGB(r: Float, g: Float, b: Float) -> (UInt8, UInt8, UInt8) {
        @inline(__always) func toLinear(_ v: Float) -> Float {
            p3ToLinearLUT[min(max(Int(v.rounded()), 0), 255)]
        }
        @inline(__always) func toSRGB(_ v: Float) -> UInt8 {
            linearToSRGBLUT[min(max(Int((v * 4095).rounded()), 0), 4095)]
        }
        let lr = toLinear(r), lg = toLinear(g), lb = toLinear(b)
        // Exact D65 Display P3 -> sRGB linear matrix.
        let sr =  1.2249401 * lr - 0.2249401 * lg
        let sg = -0.0420569 * lr + 1.0420569 * lg
        let sb = -0.0196376 * lr - 0.0786361 * lg + 1.0982737 * lb
        return (toSRGB(sr), toSRGB(sg), toSRGB(sb))
    }

    private func convertWithCoreImage(_ buffer: CVPixelBuffer, orientation: ImageOrientation, target: Int) throws -> [UInt8] {
        let image = CIImage(cvPixelBuffer: buffer)
        let extent = image.extent
        let side = min(extent.width, extent.height)
        guard side > 0 else { throw ReconstructionError.invalidFrame }
        let crop = CGRect(x: extent.midX - side / 2, y: extent.midY - side / 2, width: side, height: side)
        let scale = CGFloat(target) / side
        let resized = image.cropped(to: crop)
            .transformed(by: CGAffineTransform(translationX: -crop.minX, y: -crop.minY))
            .transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let bitmap = context.createCGImage(resized, from: CGRect(x: 0, y: 0, width: target, height: target)) else {
            throw ReconstructionError.invalidFrame
        }
        let pixels = try Self.pixels(from: bitmap, side: target)
        guard orientation != .upright else { return pixels }
        let size = target
        var rotated = pixels
        for y in 0..<size {
            for x in 0..<size {
                let destination = orientation.pixel(x: x, y: y, last: size - 1)
                let input = (y * size + x) * 4
                let output = (destination.y * size + destination.x) * 4
                rotated[output..<(output + 4)] = pixels[input..<(input + 4)]
            }
        }
        return rotated
    }

    /// Draws `image` center-cropped into `side` × `side` RGBA pixels.
    public static func pixels(from image: CGImage, side: Int) throws -> [UInt8] {
        let minSide = min(image.width, image.height)
        guard minSide > 0, side > 0 else { throw ReconstructionError.invalidFrame }
        let scale = Double(side) / Double(minSide)
        let width = Double(image.width) * scale
        let height = Double(image.height) * scale
        var rgba = [UInt8](repeating: 255, count: side * side * 4)
        try rgba.withUnsafeMutableBytes { bytes in
            guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
                  let context = CGContext(
                    data: bytes.baseAddress, width: side, height: side, bitsPerComponent: 8,
                    bytesPerRow: side * 4, space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                  ) else {
                throw ReconstructionError.invalidFrame
            }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: (Double(side) - width) / 2, y: (Double(side) - height) / 2,
                                           width: width, height: height))
        }
        return rgba
    }
}
