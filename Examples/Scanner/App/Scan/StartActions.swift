import SwiftUI
import UIKit

/// Opens the camera, replays a recording, and shows what still needs attention before scanning.
struct StartActions: View {
    let scan: ScanSession
    let setup: ModelSetup
    @Environment(\.openURL) private var openURL

    var body: some View {
        VStack(spacing: 12) {
            if let error = scan.error {
                errorMessage(error)
            }
            openCameraButton
            RecordingImportButton(scan: scan, setup: setup) {
                Label("Replay Recording", systemImage: "arrow.counterclockwise")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.glass)
            .controlSize(.large)
            if scan.needsCameraPermission {
                Button("Open Settings", systemImage: "gearshape", action: openSettings)
                    .buttonStyle(.borderless)
            }
            modelStatus
            #if DEBUG
            if ScanSession.supportsGroundTruthDepth {
                GroundTruthToggle(scan: scan)
                    .padding(.top, 8)
            }
            #endif
        }
    }

    private var openCameraButton: some View {
        Button(action: openCamera) {
            Label("Open Camera", systemImage: "camera.viewfinder")
                .font(.headline)
                .frame(maxWidth: .infinity)
        }
        .buttonStyle(.glassProminent)
        .controlSize(.extraLarge)
    }

    private func errorMessage(_ message: String) -> some View {
        Label(message, systemImage: "exclamationmark.triangle.fill")
            .font(.callout)
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
            .padding(.bottom, 4)
    }

    @ViewBuilder
    private var modelStatus: some View {
        if setup.state == .checking {
            ProgressView("Checking model")
                .font(.footnote)
                .foregroundStyle(.secondary)
        } else if !setup.isReady {
            Button("Download Model", systemImage: "arrow.down.circle") {
                setup.isPresented = true
            }
            .font(.subheadline.weight(.medium))
            .buttonStyle(.borderless)
        }
    }

    private func openCamera() {
        if setup.isReady {
            scan.start()
        } else {
            setup.isPresented = true
        }
    }

    private func openSettings() {
        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
    }
}
