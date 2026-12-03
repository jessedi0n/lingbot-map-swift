// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "lingbot-map-swift",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "LingBotMapCore", targets: ["LingBotMapCore"]),
        .library(name: "LingBotMapInference", targets: ["LingBotMapInference"]),
        .library(name: "LingBotMapCapture", targets: ["LingBotMapCapture"]),
        .library(name: "LingBotMapRendering", targets: ["LingBotMapRendering"]),
        .executable(name: "lingbot-replay", targets: ["lingbot-replay"]),
    ],
    targets: [
        .target(name: "LingBotMapCore"),
        .target(name: "LingBotMapInference", dependencies: ["LingBotMapCore"]),
        .target(name: "LingBotMapCapture", dependencies: ["LingBotMapCore"]),
        .target(name: "LingBotMapRendering", dependencies: ["LingBotMapCore"]),
        .executableTarget(name: "lingbot-replay", dependencies: ["LingBotMapCapture", "LingBotMapCore", "LingBotMapInference"]),
        .testTarget(name: "LingBotMapCoreTests", dependencies: ["LingBotMapCore"]),
        .testTarget(name: "LingBotMapCaptureTests", dependencies: ["LingBotMapCapture"]),
        .testTarget(name: "LingBotMapInferenceTests", dependencies: ["LingBotMapInference"]),
    ]
)
