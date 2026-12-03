import Foundation
import LingBotMapCore

/// Loaded 3D assets for viewing a saved scan interactively in Metal.
struct LoadedSavedScan: Sendable {
    let cloud: PointCloud
    let mesh: Mesh?
    let splats: GaussianSplatCloud?

    @concurrent
    static func load(meshURL: URL?, splatURL: URL?, pointCloudURL: URL?) async -> Self? {
        let mesh: Mesh? = meshURL.flatMap { url in
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
            return try? Mesh(plyData: data)
        }
        let splats: GaussianSplatCloud? = splatURL.flatMap { url in
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
            return try? GaussianSplatCloud(splatData: data)
        }
        var cloud: PointCloud? = pointCloudURL.flatMap { url in
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
            return try? PointCloud(plyData: data)
        }
        // Synthesize a lightweight cloud when only mesh or splat geometry exists on disk.
        if cloud == nil || cloud?.points.isEmpty == true {
            if let mesh, !mesh.positions.isEmpty {
                let points = zip(mesh.positions, mesh.colors).map { ColoredPoint(position: $0, rgb: $1) }
                cloud = try? PointCloud(points: points)
            } else if let splats, !splats.isEmpty {
                let points = splats.splats.map { ColoredPoint(position: $0.position, rgb: $0.color) }
                cloud = try? PointCloud(points: points)
            }
        }
        guard let cloud, !cloud.points.isEmpty else { return nil }
        return Self(cloud: cloud, mesh: mesh, splats: splats)
    }
}
