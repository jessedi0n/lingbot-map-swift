import SwiftUI

/// Keeps haptic overload resolution independent of the camera view hierarchy.
struct CaptureFeedback: ViewModifier {
    let viewCount: Int
    let phase: ScanSession.Phase
    let cameraIssue: CameraIssue?

    func body(content: Content) -> some View {
        let frameFeedback = content.sensoryFeedback(.impact(weight: .light), trigger: viewCount)
        let recordingFeedback = frameFeedback.sensoryFeedback(
            .impact(weight: .medium), trigger: phase, condition: Self.startedRecording
        )
        return recordingFeedback.sensoryFeedback(.warning, trigger: cameraIssue, condition: Self.hasIssue)
    }

    private static func startedRecording(_ old: ScanSession.Phase, _ new: ScanSession.Phase) -> Bool {
        old == .previewing && new == .recording
    }

    private static func hasIssue(_ old: CameraIssue?, _ new: CameraIssue?) -> Bool {
        new != nil
    }
}
