import SwiftUI

enum ResultDisplay: CaseIterable, Identifiable {
    case surface, splats, points

    var id: Self { self }

    var title: LocalizedStringKey {
        switch self {
        case .surface: "Surface"
        case .splats: "Splats"
        case .points: "Points"
        }
    }

    func available(hasSurface: Bool, hasSplats: Bool) -> Self {
        switch self {
        case .surface where !hasSurface: hasSplats ? .splats : .points
        case .splats where !hasSplats: hasSurface ? .surface : .points
        default: self
        }
    }
}
