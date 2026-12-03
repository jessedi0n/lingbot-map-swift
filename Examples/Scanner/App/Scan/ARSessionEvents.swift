import ARKit

@MainActor
final class ARSessionEvents: NSObject, ARSessionDelegate {
    private let onFrame: @MainActor (ARFrame) -> Void
    private let onFailure: @MainActor (String, Bool) -> Void
    private let onInterruption: @MainActor (Bool) -> Void

    init(
        onFrame: @escaping @MainActor (ARFrame) -> Void,
        onFailure: @escaping @MainActor (String, Bool) -> Void,
        onInterruption: @escaping @MainActor (Bool) -> Void
    ) {
        self.onFrame = onFrame
        self.onFailure = onFailure
        self.onInterruption = onInterruption
    }

    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        // ScanSession sets delegateQueue to .main. Consume the frame inline
        // so frame delivery never creates a separate backlog of Swift tasks.
        MainActor.assumeIsolated { onFrame(frame) }
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: any Error) {
        let message = error.localizedDescription
        let permissionDenied = (error as? ARError)?.code == .cameraUnauthorized
        Task { @MainActor [weak self] in self?.onFailure(message, permissionDenied) }
    }

    nonisolated func sessionWasInterrupted(_ session: ARSession) {
        Task { @MainActor [weak self] in self?.onInterruption(true) }
    }

    // Without relocalization, views after an interruption would use a different origin.
    nonisolated func sessionShouldAttemptRelocalization(_ session: ARSession) -> Bool { true }

    nonisolated func sessionInterruptionEnded(_ session: ARSession) {
        Task { @MainActor [weak self] in self?.onInterruption(false) }
    }
}
