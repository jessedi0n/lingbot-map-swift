import simd

/// How the sensor image is turned relative to the upright image the model sees.
public enum ImageOrientation: Int, Sendable {
    case upright, clockwise, upsideDown, counterclockwise

    /// Rounds `degrees` to the nearest quarter turn.
    public init(degrees: Double) {
        let quarterTurns = Int((degrees / 90).rounded())
        self = Self(rawValue: (quarterTurns % 4 + 4) % 4)!
    }

    /// Where a sensor pixel lands in the upright image.
    public func pixel(x: Int, y: Int, last: Int) -> (x: Int, y: Int) {
        pixel(x: x, y: y, in: FrameSize(square: last + 1))
    }

    /// The output size after rotating an image.
    public func oriented(_ size: FrameSize) -> FrameSize {
        switch self {
        case .clockwise, .counterclockwise: FrameSize(width: size.height, height: size.width)
        case .upright, .upsideDown: size
        }
    }

    public func pixel(x: Int, y: Int, in size: FrameSize) -> (x: Int, y: Int) {
        let lastX = size.width - 1, lastY = size.height - 1
        return switch self {
        case .upright: (x, y)
        case .clockwise: (lastY - y, x)
        case .upsideDown: (lastX - x, lastY - y)
        case .counterclockwise: (y, lastX - x)
        }
    }

    /// Sensor intrinsics expressed in the upright image.
    public func intrinsics(_ source: SIMD4<Float>, side: Int) -> SIMD4<Float> {
        intrinsics(source, imageSize: SIMD2(repeating: Float(side)))
    }

    public func intrinsics(_ source: SIMD4<Float>, imageSize: SIMD2<Float>) -> SIMD4<Float> {
        let lastX = imageSize.x - 1, lastY = imageSize.y - 1
        switch self {
        case .upright: return source
        case .clockwise: return SIMD4(source.y, source.x, lastY - source.w, source.z)
        case .upsideDown: return SIMD4(source.x, source.y, lastX - source.z, lastY - source.w)
        case .counterclockwise: return SIMD4(source.y, source.x, source.w, lastX - source.z)
        }
    }

    /// Maps upright image camera axes to sensor camera axes.
    public var cameraToSensorAxes: simd_float4x4 {
        let x: SIMD4<Float>
        let y: SIMD4<Float>
        switch self {
        case .upright: return matrix_identity_float4x4
        case .clockwise: (x, y) = (SIMD4(0, -1, 0, 0), SIMD4(1, 0, 0, 0))
        case .upsideDown: (x, y) = (SIMD4(-1, 0, 0, 0), SIMD4(0, -1, 0, 0))
        case .counterclockwise: (x, y) = (SIMD4(0, 1, 0, 0), SIMD4(-1, 0, 0, 0))
        }
        return simd_float4x4(columns: (x, y, SIMD4(0, 0, 1, 0), SIMD4(0, 0, 0, 1)))
    }
}
