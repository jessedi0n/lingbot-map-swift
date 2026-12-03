import SwiftUI

struct ScanShareItem: Identifiable {
    let id: ScanLibrary.Artifact
    let title: LocalizedStringKey
    let url: URL

    @MainActor
    static func available(from scan: ScanSession) -> [Self] {
        available { artifact in
            switch artifact {
            case .usdz: scan.usdzURL
            case .splat: scan.splatURL
            case .mesh: scan.meshURL
            case .pointCloud: scan.pointCloudURL
            case .video: scan.videoURL
            case .recording: scan.recordingURL
            case .groundTruth: scan.groundTruthURL
            case .metadata, .thumbnail: nil
            }
        }
    }

    @MainActor
    static func available(for scan: SavedScan, in library: ScanLibrary) -> [Self] {
        available { library.url(for: scan, artifact: $0) }
    }

    private static func available(urlFor: (ScanLibrary.Artifact) -> URL?) -> [Self] {
        let formats: [(ScanLibrary.Artifact, LocalizedStringKey)] = [
            (.usdz, "3D Model (USDZ)"),
            (.splat, "3D Splats (.splat)"),
            (.mesh, "Mesh (PLY)"),
            (.pointCloud, "Point Cloud (PLY)"),
            (.video, "Camera Video"),
            (.recording, "Scan Recording (.lingbotscan)"),
            (.groundTruth, "Ground Truth (.depth)")
        ]
        return formats.compactMap { artifact, title in
            urlFor(artifact).map { Self(id: artifact, title: title, url: $0) }
        }
    }
}
