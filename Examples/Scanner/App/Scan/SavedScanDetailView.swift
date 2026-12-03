import LingBotMapCore
import LingBotMapRendering
import SwiftUI

/// Interactive Metal 3D inspector for a saved scan, with AR Quick Look, Share, and scan details.
struct SavedScanDetailView: View {
    let scan: SavedScan
    let library: ScanLibrary

    @Environment(\.dismiss) private var dismiss
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @State private var loaded: LoadedSavedScan?
    @State private var isLoading = true
    @State private var display = ResultDisplay.surface
    @State private var arModel: URL?
    @State private var isShowingInfo = false
    @State private var isConfirmingDelete = false

    var body: some View {
        content
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(.black)
            .preferredColorScheme(.dark)
            .navigationTitle(scan.createdAt.formatted(date: .abbreviated, time: .omitted))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar(.hidden, for: .tabBar)
            .toolbar { toolbar }
            .arQuickLook(item: $arModel)
            .sheet(isPresented: $isShowingInfo) {
                SavedScanInfoSheet(scan: scan, onDelete: requestDelete)
            }
            .confirmationDialog("Delete this scan?", isPresented: $isConfirmingDelete, titleVisibility: .visible) {
                Button("Delete Scan", role: .destructive, action: deleteScan)
            } message: {
                Text("This removes the scan and its files from this iPhone.")
            }
            .task(id: scan.id) { await loadGeometry() }
    }

    private var activeDisplay: ResultDisplay {
        display.available(hasSurface: loaded?.mesh != nil, hasSplats: loaded?.splats != nil)
    }

    private var modes: [ResultDisplay] {
        let hasSurface = loaded?.mesh != nil
        let hasSplats = loaded?.splats != nil
        return ResultDisplay.allCases.filter { $0 == $0.available(hasSurface: hasSurface, hasSplats: hasSplats) }
    }

    @ViewBuilder
    private var content: some View {
        if let loaded {
            PointCloudViewer(
                cloud: loaded.cloud,
                mesh: activeDisplay == .surface ? loaded.mesh : nil,
                splats: activeDisplay == .splats ? loaded.splats : nil
            )
            .ignoresSafeArea(edges: .bottom)
            .safeAreaInset(edge: .bottom, spacing: 0) {
                bottomControls(loaded: loaded)
            }
        } else if isLoading {
            loadingPlaceholder
        } else {
            fallbackPreview
        }
    }

    private var loadingPlaceholder: some View {
        ZStack {
            if let url = library.url(for: scan, artifact: .thumbnail) {
                SavedScanThumbnail(url: url)
                    .aspectRatio(4 / 3, contentMode: .fit)
                    .opacity(0.35)
                    .padding()
            }
            ProgressView("Loading 3D scan")
                .padding(16)
                .glassEffect(in: .rect(cornerRadius: 20))
        }
    }

    private var fallbackPreview: some View {
        VStack(spacing: 16) {
            if let url = library.url(for: scan, artifact: .thumbnail) {
                SavedScanThumbnail(url: url)
                    .aspectRatio(4 / 3, contentMode: .fit)
                    .clipShape(.rect(cornerRadius: 16))
                    .padding(.horizontal)
            }
            ContentUnavailableView(
                "3D Preview Unavailable",
                systemImage: "cube.transparent",
                description: Text("No mesh, splat, or point cloud file was found for this scan.")
            )
        }
    }

    private func bottomControls(loaded: LoadedSavedScan) -> some View {
        VStack(spacing: 8) {
            if modes.count > 1 {
                if dynamicTypeSize.isAccessibilitySize {
                    modePicker.pickerStyle(.menu)
                } else {
                    modePicker.pickerStyle(.segmented)
                }
            }
            Text(geometryLabel(loaded: loaded))
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
        }
        .padding(14)
        .frame(maxWidth: 380)
        .glassEffect(in: .rect(cornerRadius: 24))
        .padding(.horizontal, 16)
        .padding(.bottom, 8)
    }

    private var modePicker: some View {
        Picker("Display", selection: $display) {
            ForEach(modes) { mode in
                Text(mode.title).tag(mode)
            }
        }
    }

    private func geometryLabel(loaded: LoadedSavedScan) -> LocalizedStringKey {
        switch activeDisplay {
        case .surface:
            if let mesh = loaded.mesh {
                return "\(mesh.triangleCount.formatted()) triangles · \(scan.dimensionsLabel)"
            }
        case .splats:
            if let splats = loaded.splats {
                return "\(splats.count.formatted()) splats · \(scan.dimensionsLabel)"
            }
        case .points:
            break
        }
        return "\(loaded.cloud.points.count.formatted()) points · \(scan.dimensionsLabel)"
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        if let url = library.url(for: scan, artifact: .usdz) {
            ToolbarItem(placement: .topBarTrailing) {
                Button("View in AR", systemImage: "arkit") { arModel = url }
            }
        }
        let items = ScanShareItem.available(for: scan, in: library)
        if !items.isEmpty {
            ToolbarItem(placement: .topBarTrailing) {
                ScanShareMenu(items: items)
            }
        }
        ToolbarItem(placement: .topBarTrailing) {
            Button("Scan Details", systemImage: "info.circle") { isShowingInfo = true }
        }
    }

    private func loadGeometry() async {
        isLoading = true
        let meshURL = library.url(for: scan, artifact: .mesh)
        let splatURL = library.url(for: scan, artifact: .splat)
        let pointCloudURL = library.url(for: scan, artifact: .pointCloud)
        let result = await LoadedSavedScan.load(meshURL: meshURL, splatURL: splatURL, pointCloudURL: pointCloudURL)
        guard !Task.isCancelled else { return }
        loaded = result
        display = activeDisplay
        isLoading = false
    }

    private func requestDelete() {
        isShowingInfo = false
        isConfirmingDelete = true
    }

    private func deleteScan() {
        library.delete(scan)
        dismiss()
    }
}

/// Metadata and destructive delete sheet opened from the info button in `SavedScanDetailView`.
private struct SavedScanInfoSheet: View {
    let scan: SavedScan
    let onDelete: () -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent("Captured", value: scan.createdAt.formatted(date: .abbreviated, time: .shortened))
                    LabeledContent("Dimensions", value: scan.dimensionsLabel)
                    if scan.triangleCount > 0 { LabeledContent("Triangles", value: scan.triangleCount.formatted()) }
                    if scan.splatCount > 0 { LabeledContent("Splats", value: scan.splatCount.formatted()) }
                    LabeledContent("Points", value: scan.pointCount.formatted())
                }
                .monospacedDigit()

                Section {
                    Button("Delete Scan", systemImage: "trash", role: .destructive, action: onDelete)
                }
            }
            .navigationTitle("Scan Details")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
    }
}
