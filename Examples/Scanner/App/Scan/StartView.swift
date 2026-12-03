import SwiftUI

/// The Scan tab: a short introduction above the actions that start a scan.
struct StartView: View {
    let scan: ScanSession
    let setup: ModelSetup

    var body: some View {
        GeometryReader { proxy in
            ScrollView {
                layout
                    .frame(maxWidth: 440)
                    .padding(.horizontal, 24)
                    .padding(.vertical, 20)
                    .frame(maxWidth: .infinity, minHeight: proxy.size.height)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .disabled(setup.state == .checking)
    }

    private var layout: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 24)
            introduction
            Spacer(minLength: 40)
            StartActions(scan: scan, setup: setup)
        }
    }

    private var introduction: some View {
        VStack(spacing: 14) {
            Image(systemName: "view.3d")
                .font(.system(size: 44, weight: .regular))
                .foregroundStyle(.tint)
                .frame(width: 96, height: 96)
                .glassEffect(in: .circle)
                .accessibilityHidden(true)
                .padding(.bottom, 6)
            Text("LingBot-Map")
                .font(.largeTitle.bold())
                .accessibilityAddTraits(.isHeader)
            Text("On-device 3D reconstruction from your iPhone camera.")
                .font(.body)
                .foregroundStyle(.secondary)
        }
        .multilineTextAlignment(.center)
    }
}
