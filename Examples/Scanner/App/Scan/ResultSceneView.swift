import LingBotMapCore
import LingBotMapRendering
import SwiftUI

/// The 3D scan with a compact floating bar for the display mode and geometry count.
struct ResultSceneView: View {
    let cloud: PointCloud
    let scan: ScanSession
    @Binding var display: ResultDisplay
    let activeDisplay: ResultDisplay
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    var body: some View {
        PointCloudViewer(
            cloud: cloud,
            mesh: activeDisplay == .surface ? scan.mesh : nil,
            texturedMesh: activeDisplay == .surface ? scan.texturedMesh : nil,
            splats: activeDisplay == .splats ? scan.splats : nil
        )
        .ignoresSafeArea(edges: .bottom)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            controls
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .frame(maxWidth: 360)
                .glassEffect(in: .rect(cornerRadius: 24))
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 16)
                .padding(.bottom, 8)
        }
    }

    @ViewBuilder
    private var controls: some View {
        if scan.phase == .finishing {
            FinishingProgressView(scan: scan)
                .padding(.horizontal, 4)
                .padding(.vertical, 2)
        } else {
            VStack(spacing: 8) {
                if modes.count > 1 {
                    if dynamicTypeSize.isAccessibilitySize {
                        picker.pickerStyle(.menu)
                    } else {
                        picker.pickerStyle(.segmented)
                    }
                }
                geometrySummary
            }
        }
    }

    private var modes: [ResultDisplay] {
        ResultDisplay.allCases.filter { $0 == $0.available(hasSurface: scan.mesh != nil, hasSplats: scan.splats != nil) }
    }

    private var picker: some View {
        Picker("Display", selection: $display) {
            ForEach(modes) { mode in
                Text(mode.title).tag(mode)
            }
        }
    }

    private var geometrySummary: some View {
        Text(geometryLabel)
            .font(.footnote.monospacedDigit())
            .foregroundStyle(.secondary)
    }

    private var geometryLabel: LocalizedStringKey {
        switch activeDisplay {
        case .surface:
            if let mesh = scan.texturedMesh?.mesh ?? scan.mesh {
                return "\(mesh.triangleCount.formatted()) triangles"
            }
        case .splats:
            if let splats = scan.splats {
                return "\(splats.count.formatted()) splats"
            }
        case .points:
            break
        }
        return "\(cloud.points.count.formatted()) points"
    }
}
