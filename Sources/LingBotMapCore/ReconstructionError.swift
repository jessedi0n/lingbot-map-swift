import Foundation

public enum ReconstructionError: LocalizedError, Equatable, Sendable {
    /// The Core ML packages or their manifest are not in the bundle.
    case missingModels
    /// A model returned data in an unexpected shape.
    case incompatibleModel(String)
    /// An image could not be read or converted.
    case invalidFrame
    /// Too little reliable depth to place points.
    case invalidGeometry
    /// The depth of a window disagrees with the tracked camera motion.
    case unstableDepth

    public var errorDescription: String? {
        switch self {
        case .missingModels:
            String(localized: "The reconstruction models are missing. Run scripts/fetch_models.sh and rebuild.")
        case .incompatibleModel(let name):
            String(localized: "\(name) returned unexpected model data.")
        case .invalidFrame:
            String(localized: "A camera frame could not be read.")
        case .invalidGeometry:
            String(localized: "Couldn’t recover reliable geometry. Move slowly and keep the same area in view.")
        case .unstableDepth:
            String(localized: "The scan needs more consistent depth. Try a well-lit, still scene and move slowly.")
        }
    }
}
