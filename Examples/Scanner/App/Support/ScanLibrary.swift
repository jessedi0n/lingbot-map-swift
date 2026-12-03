import CoreGraphics
import Foundation
import ImageIO
import LingBotMapCore
import Observation
import OSLog
import UniformTypeIdentifiers
import simd

/// Metadata persisted beside a completed scan's exported files in `Documents/Scans/<id>/`.
struct SavedScan: Identifiable, Codable, Hashable, Sendable {
    let id: UUID
    let createdAt: Date
    /// Shared filename prefix for this scan's exports, e.g. `Scan-20261202T191000`.
    let filePrefix: String
    let pointCount: Int
    let triangleCount: Int
    let splatCount: Int
    /// Robust (2nd–98th percentile) bounding-box dimensions in Y-up meters (width X, height Y, depth Z).
    let widthMeters: Float
    let heightMeters: Float
    let depthMeters: Float
    let hasUSDZ: Bool
    let hasSplat: Bool
    let hasMesh: Bool
    let hasPointCloud: Bool
    let hasVideo: Bool
    let hasRecording: Bool
    let hasGroundTruth: Bool
    let hasThumbnail: Bool

    init(
        id: UUID,
        createdAt: Date,
        filePrefix: String,
        pointCount: Int,
        triangleCount: Int,
        splatCount: Int,
        widthMeters: Float,
        heightMeters: Float,
        depthMeters: Float,
        hasUSDZ: Bool,
        hasSplat: Bool,
        hasMesh: Bool,
        hasPointCloud: Bool,
        hasVideo: Bool,
        hasRecording: Bool,
        hasGroundTruth: Bool = false,
        hasThumbnail: Bool
    ) {
        self.id = id
        self.createdAt = createdAt
        self.filePrefix = filePrefix
        self.pointCount = pointCount
        self.triangleCount = triangleCount
        self.splatCount = splatCount
        self.widthMeters = widthMeters
        self.heightMeters = heightMeters
        self.depthMeters = depthMeters
        self.hasUSDZ = hasUSDZ
        self.hasSplat = hasSplat
        self.hasMesh = hasMesh
        self.hasPointCloud = hasPointCloud
        self.hasVideo = hasVideo
        self.hasRecording = hasRecording
        self.hasGroundTruth = hasGroundTruth
        self.hasThumbnail = hasThumbnail
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        filePrefix = try c.decodeIfPresent(String.self, forKey: .filePrefix) ?? "scan"
        pointCount = try c.decodeIfPresent(Int.self, forKey: .pointCount) ?? 0
        triangleCount = try c.decodeIfPresent(Int.self, forKey: .triangleCount) ?? 0
        splatCount = try c.decodeIfPresent(Int.self, forKey: .splatCount) ?? 0
        widthMeters = try c.decodeIfPresent(Float.self, forKey: .widthMeters) ?? 0
        heightMeters = try c.decodeIfPresent(Float.self, forKey: .heightMeters) ?? 0
        depthMeters = try c.decodeIfPresent(Float.self, forKey: .depthMeters) ?? 0
        hasUSDZ = try c.decodeIfPresent(Bool.self, forKey: .hasUSDZ) ?? false
        hasSplat = try c.decodeIfPresent(Bool.self, forKey: .hasSplat) ?? false
        hasMesh = try c.decodeIfPresent(Bool.self, forKey: .hasMesh) ?? false
        hasPointCloud = try c.decodeIfPresent(Bool.self, forKey: .hasPointCloud) ?? false
        hasVideo = try c.decodeIfPresent(Bool.self, forKey: .hasVideo) ?? false
        hasRecording = try c.decodeIfPresent(Bool.self, forKey: .hasRecording) ?? false
        hasGroundTruth = try c.decodeIfPresent(Bool.self, forKey: .hasGroundTruth) ?? false
        hasThumbnail = try c.decodeIfPresent(Bool.self, forKey: .hasThumbnail) ?? false
    }

    var dimensionsLabel: String {
        String(format: "%.1f × %.1f × %.1f m", widthMeters, depthMeters, heightMeters)
    }

    var summaryLabel: String {
        if triangleCount > 0 {
            return "\(triangleCount.formatted()) tris · \(dimensionsLabel)"
        }
        return "\(pointCount.formatted()) pts · \(dimensionsLabel)"
    }
}

/// Manages persistent finished scans stored under `Documents/Scans/` (excluded from iCloud backup).
@MainActor
@Observable
final class ScanLibrary {
    enum Artifact {
        case metadata
        case thumbnail
        case usdz
        case splat
        case mesh
        case pointCloud
        case video
        case recording
        case groundTruth

        func filename(prefix: String) -> String {
            switch self {
            case .metadata: "metadata.json"
            case .thumbnail: "thumbnail.jpg"
            case .usdz: "\(prefix).usdz"
            case .splat: "\(prefix).splat"
            case .mesh: "\(prefix)-mesh.ply"
            case .pointCloud: "\(prefix).ply"
            case .video: "\(prefix).mov"
            case .recording: "\(prefix).lingbotscan"
            case .groundTruth: "\(prefix).depth"
            }
        }
    }

    private(set) var scans: [SavedScan] = []
    @ObservationIgnored private let rootDirectory: URL
    @ObservationIgnored private let logger = Logger(subsystem: "LingBotScanner", category: "library")

    init(rootDirectory: URL? = nil) {
        self.rootDirectory = rootDirectory ?? URL.documentsDirectory.appending(path: "Scans", directoryHint: .isDirectory)
    }

    func load() async {
        let root = rootDirectory
        let loaded = await Self.readAllMetadata(in: root)
        scans = loaded
    }

    func directory(for id: UUID) -> URL {
        rootDirectory.appending(path: id.uuidString, directoryHint: .isDirectory)
    }

    /// Pure URL construction using the metadata flags (no disk I/O on the main thread).
    func url(for scan: SavedScan, artifact: Artifact) -> URL? {
        let available: Bool = switch artifact {
        case .metadata: true
        case .thumbnail: scan.hasThumbnail
        case .usdz: scan.hasUSDZ
        case .splat: scan.hasSplat
        case .mesh: scan.hasMesh
        case .pointCloud: scan.hasPointCloud
        case .video: scan.hasVideo
        case .recording: scan.hasRecording
        case .groundTruth: scan.hasGroundTruth
        }
        guard available else { return nil }
        return directory(for: scan.id).appending(path: artifact.filename(prefix: scan.filePrefix))
    }

    /// Creates `Documents/Scans/<id>/` ahead of export so files are written straight to their final URLs.
    func prepareDirectory(for id: UUID) async -> URL? {
        let root = rootDirectory
        do {
            return try await Self.createScanDirectory(id: id, root: root)
        } catch {
            logger.error("Failed to create scan directory: \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    /// Writes the thumbnail and `metadata.json` for a scan whose exports are already in `directory(for: id)`.
    func finalize(
        id: UUID,
        filePrefix: String,
        cloud: PointCloud,
        triangleCount: Int,
        splatCount: Int,
        hasUSDZ: Bool,
        hasSplat: Bool,
        hasMesh: Bool,
        hasPointCloud: Bool,
        hasVideo: Bool,
        hasRecording: Bool,
        hasGroundTruth: Bool = false,
        thumbnailKeyframe: KeyframeImage?
    ) async {
        let folder = directory(for: id)
        do {
            let saved = try await Self.writeMetadata(
                id: id,
                folder: folder,
                filePrefix: filePrefix,
                cloud: cloud,
                triangleCount: triangleCount,
                splatCount: splatCount,
                hasUSDZ: hasUSDZ,
                hasSplat: hasSplat,
                hasMesh: hasMesh,
                hasPointCloud: hasPointCloud,
                hasVideo: hasVideo,
                hasRecording: hasRecording,
                hasGroundTruth: hasGroundTruth,
                thumbnailKeyframe: thumbnailKeyframe
            )
            scans.insert(saved, at: 0)
        } catch {
            logger.error("Failed to finalize scan metadata: \(error.localizedDescription, privacy: .public)")
        }
    }

    func removeUnfinishedDirectory(for id: UUID) {
        let dir = directory(for: id)
        Task.detached(priority: .utility) {
            try? FileManager.default.removeItem(at: dir)
        }
    }

    func delete(_ scan: SavedScan) {
        let dir = directory(for: scan.id)
        scans.removeAll { $0.id == scan.id }
        Task.detached(priority: .utility) {
            try? FileManager.default.removeItem(at: dir)
        }
    }

    func delete(at offsets: IndexSet) {
        let targets = offsets.map { scans[$0] }
        for scan in targets { delete(scan) }
    }

    /// Robust 2nd–98th percentile Y-up bounding-box dimensions `(widthX, heightY, depthZ)` in meters,
    /// ignoring stray outlier points.
    nonisolated private static func dimensions(of cloud: PointCloud) -> SIMD3<Float> {
        let count = cloud.points.count
        guard count > 0 else { return .zero }
        var xs = [Float]()
        var ys = [Float]()
        var zs = [Float]()
        xs.reserveCapacity(count)
        ys.reserveCapacity(count)
        zs.reserveCapacity(count)
        for point in cloud.points {
            xs.append(point.position.x)
            ys.append(-point.position.y)
            zs.append(-point.position.z)
        }
        xs.sort(); ys.sort(); zs.sort()
        let lo = min(count - 1, Int(Double(count) * 0.02))
        let hi = max(lo, min(count - 1, Int(Double(count) * 0.98)))
        return SIMD3(max(xs[hi] - xs[lo], 0), max(ys[hi] - ys[lo], 0), max(zs[hi] - zs[lo], 0))
    }

    @concurrent
    private static func createScanDirectory(id: UUID, root: URL) async throws -> URL {
        let files = FileManager.default
        if !files.fileExists(atPath: root.path(percentEncoded: false)) {
            try files.createDirectory(at: root, withIntermediateDirectories: true)
        }
        var excludedRoot = root
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? excludedRoot.setResourceValues(values)

        let folder = root.appending(path: id.uuidString, directoryHint: .isDirectory)
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    @concurrent
    private static func readAllMetadata(in root: URL) async -> [SavedScan] {
        let files = FileManager.default
        guard let folders = try? files.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey], options: [.skipsHiddenFiles]
        ) else { return [] }

        var excludedRoot = root
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? excludedRoot.setResourceValues(values)

        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        var results: [SavedScan] = []
        for folder in folders {
            let metadataURL = folder.appending(path: Artifact.metadata.filename(prefix: ""))
            guard let data = try? Data(contentsOf: metadataURL),
                  let item = try? decoder.decode(SavedScan.self, from: data) else {
                // Clean up orphan folders left by an interrupted export on an earlier launch.
                if let modified = (try? folder.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
                   Date.now.timeIntervalSince(modified) > 60 {
                    try? files.removeItem(at: folder)
                }
                continue
            }
            func exists(_ flag: Bool, _ artifact: Artifact) -> Bool {
                guard flag else { return false }
                let path = folder.appending(path: artifact.filename(prefix: item.filePrefix)).path(percentEncoded: false)
                return files.fileExists(atPath: path)
            }
            results.append(SavedScan(
                id: item.id,
                createdAt: item.createdAt,
                filePrefix: item.filePrefix,
                pointCount: item.pointCount,
                triangleCount: item.triangleCount,
                splatCount: item.splatCount,
                widthMeters: item.widthMeters,
                heightMeters: item.heightMeters,
                depthMeters: item.depthMeters,
                hasUSDZ: exists(item.hasUSDZ, .usdz),
                hasSplat: exists(item.hasSplat, .splat),
                hasMesh: exists(item.hasMesh, .mesh),
                hasPointCloud: exists(item.hasPointCloud, .pointCloud),
                hasVideo: exists(item.hasVideo, .video),
                hasRecording: exists(item.hasRecording, .recording),
                hasGroundTruth: exists(item.hasGroundTruth, .groundTruth),
                hasThumbnail: exists(item.hasThumbnail, .thumbnail)
            ))
        }
        return results.sorted { $0.createdAt > $1.createdAt }
    }

    @concurrent
    private static func writeMetadata(
        id: UUID,
        folder: URL,
        filePrefix: String,
        cloud: PointCloud,
        triangleCount: Int,
        splatCount: Int,
        hasUSDZ: Bool,
        hasSplat: Bool,
        hasMesh: Bool,
        hasPointCloud: Bool,
        hasVideo: Bool,
        hasRecording: Bool,
        hasGroundTruth: Bool,
        thumbnailKeyframe: KeyframeImage?
    ) async throws -> SavedScan {
        let dims = dimensions(of: cloud)
        var hasThumbnail = false
        if let thumbnailKeyframe, let jpeg = makeThumbnailJPEG(from: thumbnailKeyframe, maxPixelSize: 320) {
            let thumbURL = folder.appending(path: Artifact.thumbnail.filename(prefix: filePrefix))
            if (try? jpeg.write(to: thumbURL, options: .atomic)) != nil {
                hasThumbnail = true
            }
        }

        let saved = SavedScan(
            id: id,
            createdAt: .now,
            filePrefix: filePrefix,
            pointCount: cloud.points.count,
            triangleCount: triangleCount,
            splatCount: splatCount,
            widthMeters: dims.x,
            heightMeters: dims.y,
            depthMeters: dims.z,
            hasUSDZ: hasUSDZ,
            hasSplat: hasSplat,
            hasMesh: hasMesh,
            hasPointCloud: hasPointCloud,
            hasVideo: hasVideo,
            hasRecording: hasRecording,
            hasGroundTruth: hasGroundTruth,
            hasThumbnail: hasThumbnail
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let metadata = try encoder.encode(saved)
        try metadata.write(to: folder.appending(path: Artifact.metadata.filename(prefix: filePrefix)), options: .atomic)
        return saved
    }

    /// Downscales a compressed HEIC/JPEG keyframe into a lightweight JPEG thumbnail.
    nonisolated private static func makeThumbnailJPEG(from keyframe: KeyframeImage, maxPixelSize: Int) -> Data? {
        guard let source = CGImageSourceCreateWithData(keyframe.encodedData as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil) else {
            return nil
        }
        CGImageDestinationAddImage(destination, cgImage, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }
}
