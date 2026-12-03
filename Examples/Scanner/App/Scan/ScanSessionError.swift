import Foundation

enum ScanSessionError: LocalizedError {
    case unsupported
    case cameraDenied
    case tooFewViews
    case cameraStartup
    case cameraBlack

    var errorDescription: String? {
        switch self {
        case .unsupported: String(localized: "Scanning needs an iPhone that supports AR world tracking.")
        case .cameraDenied: String(localized: "Allow camera access in Settings to scan.")
        case .tooFewViews: String(localized: "Move sideways for at least three overlapping views before stopping.")
        case .cameraStartup: String(localized: "The camera didn’t start. Close other camera apps and try again.")
        case .cameraBlack: String(localized: "The camera only delivered a black image. Uncover the lens and try again.")
        }
    }
}
