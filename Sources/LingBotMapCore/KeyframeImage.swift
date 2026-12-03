import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// A compressed high-resolution camera keyframe (square upright sRGB crop) paired with a
/// `ScanFrame.id`, used for crisp texture-atlas baking without retaining camera pixel buffers.
public struct KeyframeImage: Sendable {
    public let frameID: Int
    public let side: Int
    /// HEIC or JPEG encoded image data.
    public let encodedData: Data

    public init(frameID: Int, side: Int, encodedData: Data) {
        self.frameID = frameID
        self.side = side
        self.encodedData = encodedData
    }

    /// Encodes tightly packed RGBA8 pixels (`side × side × 4`) into HEIC (or JPEG fallback).
    public static func encode(frameID: Int, rgba: [UInt8], side: Int, quality: Float = 0.85) throws -> KeyframeImage {
        guard side > 0, rgba.count == side * side * 4,
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(rgba) as CFData),
              let image = CGImage(
                width: side, height: side,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: side * 4,
                space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ) else {
            throw ReconstructionError.invalidFrame
        }
        let buffer = NSMutableData()
        let type = (CGImageDestinationCopyTypeIdentifiers() as? [String])?.contains(UTType.heic.identifier) == true
            ? UTType.heic.identifier as CFString
            : UTType.jpeg.identifier as CFString
        guard let destination = CGImageDestinationCreateWithData(buffer, type, 1, nil) else {
            throw ReconstructionError.invalidFrame
        }
        let options: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
        CGImageDestinationAddImage(destination, image, options as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw ReconstructionError.invalidFrame
        }
        return KeyframeImage(frameID: frameID, side: side, encodedData: buffer as Data)
    }

    /// Decodes the compressed keyframe back into tightly packed sRGB RGBA8 pixels (`side × side × 4`).
    public func decodeRGBA() -> [UInt8]? {
        guard side > 0,
              let source = CGImageSourceCreateWithData(encodedData as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        var rgba = [UInt8](repeating: 255, count: side * side * 4)
        let ok = rgba.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(
                data: bytes.baseAddress, width: side, height: side, bitsPerComponent: 8,
                bytesPerRow: side * 4, space: colorSpace,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
            return true
        }
        return ok ? rgba : nil
    }
}
