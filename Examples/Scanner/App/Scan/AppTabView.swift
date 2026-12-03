import SwiftUI

/// The main interface: start a scan, or browse scans saved on this iPhone.
struct AppTabView: View {
    enum Destination: Hashable {
        case scan
        case library
    }

    let scan: ScanSession
    let setup: ModelSetup
    let library: ScanLibrary
    @State private var selection = Destination.scan

    var body: some View {
        TabView(selection: $selection) {
            Tab("Scan", systemImage: "viewfinder", value: Destination.scan) {
                StartView(scan: scan, setup: setup)
            }
            Tab("Library", systemImage: "square.stack.3d.up", value: Destination.library) {
                ScanLibraryView(scan: scan, setup: setup, library: library)
            }
        }
        .onChange(of: scan.error) { _, error in
            // Errors, such as a recording that can't be imported, appear on the Scan tab.
            if error != nil, scan.phase == .ready { selection = .scan }
        }
    }
}
