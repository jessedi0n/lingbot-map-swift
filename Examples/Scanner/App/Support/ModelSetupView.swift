import SwiftUI

/// Downloads and compiles the on-device reconstruction model.
struct ModelSetupView: View {
    let setup: ModelSetup

    @Environment(\.dismiss) private var dismiss
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ScrollView {
            VStack(spacing: 24) {
                introduction
                ModelSetupStatus(state: setup.state)
                    .frame(maxWidth: .infinity)
                actions
            }
            .frame(maxWidth: 400)
            .padding(.horizontal, 24)
            .padding(.top, 32)
            .padding(.bottom, 16)
            .frame(maxWidth: .infinity)
        }
        .scrollBounceBehavior(.basedOnSize)
        .presentationDetents(dynamicTypeSize.isAccessibilitySize ? [.large] : [.medium, .large])
        .presentationDragIndicator(isPreparing ? .hidden : .visible)
        .interactiveDismissDisabled(isPreparing)
        .animation(reduceMotion ? nil : .default, value: isPreparing)
    }

    private var isPreparing: Bool {
        if case .preparing = setup.state { true } else { false }
    }

    private var introduction: some View {
        VStack(spacing: 12) {
            Image(systemName: "arrow.down.circle")
                .font(.system(size: 44))
                .foregroundStyle(.tint)
                .accessibilityHidden(true)
            Text("Download Model")
                .font(.title2.bold())
                .accessibilityAddTraits(.isHeader)
            Text("Download the model once to build scans offline on this iPhone. Wi‑Fi is recommended.")
                .foregroundStyle(.secondary)
        }
        .multilineTextAlignment(.center)
    }

    @ViewBuilder
    private var actions: some View {
        switch setup.state {
        case .needed, .failed:
            VStack(spacing: 10) {
                downloadButton
                Button(action: close) {
                    Text("Not Now").frame(maxWidth: .infinity)
                }
                .buttonStyle(.glass)
            }
            .controlSize(.large)
        case .preparing:
            Button(role: .cancel, action: setup.cancel) {
                Text("Cancel").frame(maxWidth: .infinity)
            }
            .buttonStyle(.glass)
            .controlSize(.large)
        case .checking, .ready:
            EmptyView()
        }
    }

    private var downloadButton: some View {
        let retry = setup.state != .needed
        return Button(action: setup.download) {
            Label(retry ? "Try Again" : "Download", systemImage: retry ? "arrow.clockwise" : "arrow.down")
                .font(.headline)
                .frame(maxWidth: .infinity)
        }
        .buttonStyle(.glassProminent)
    }

    private func close() { dismiss() }
}
