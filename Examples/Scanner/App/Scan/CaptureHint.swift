import SwiftUI

/// Guidance shown while scanning.
enum CaptureHint: Equatable {
    case findingPosition
    case preparingPreview
    case readyToScan
    case needsTexture
    case needsLight
    case tooFast
    case relocalizing
    case waitingForTracking
    case checkingCamera
    case cameraBlack
    case cameraPaused
    case cameraInterrupted
    case reconnecting
    case moveSideways
    case keepMoving
    case lowOverlap
    case littleDepth
    case frameUnreadable
    case processingStopped

    var text: LocalizedStringResource {
        switch self {
        case .findingPosition: "Finding camera position"
        case .preparingPreview: "Preparing live 3D engine…"
        case .readyToScan: "Frame your space, then tap Record"
        case .needsTexture: "Aim at a textured surface"
        case .needsLight: "Point at a well-lit area with visible detail"
        case .tooFast: "Slow down"
        case .relocalizing: "Return to the area you just scanned"
        case .waitingForTracking: "Waiting for tracking"
        case .checkingCamera: "Checking camera"
        case .cameraBlack: "Camera image is black"
        case .cameraPaused: "Camera paused"
        case .cameraInterrupted: "Camera interrupted"
        case .reconnecting: "Reconnecting camera"
        case .moveSideways: "Move sideways, keeping part of the last view in frame"
        case .keepMoving: "Keep moving slowly"
        case .lowOverlap: "Too little overlap. Keep the same area in view."
        case .littleDepth: "Little reliable depth yet. Try another angle."
        case .frameUnreadable: "Couldn’t read this frame. Retrying."
        case .processingStopped: "3D processing stopped. Recording continues."
        }
    }
}

/// Why the camera image can't be used right now.
enum CameraIssue {
    case black
    case stalled
}
