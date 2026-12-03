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
        switch self {
        case .upright: (x, y)
        case .clockwise: (last - y, x)
        case .upsideDown: (last - x, last - y)
        case .counterclockwise: (y, last - x)
        }
    }

    /// Sensor intrinsics expressed in the upright image.
    public func intrinsics(_ source: SIMD4<Float>, side: Int) -> SIMD4<Float> {
        let last = Float(side - 1)
        switch self {
        case .upright: return source
        case .clockwise: return SIMD4(source.y, source.x, last - source.w, source.z)
        case .upsideDown: return SIMD4(source.x, source.y, last - source.z, last - source.w)
        case .counterclockwise: return SIMD4(source.y, source.x, source.w, last - source.z)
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
