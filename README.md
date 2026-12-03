# lingbot-map-swift

**On-device, camera-only 3D scanning for iPhone and Apple Silicon — no LiDAR, no cloud.**

[![Swift 6.2](https://img.shields.io/badge/Swift-6.2-F05138?logo=swift&logoColor=white)](https://swift.org)
[![Platforms](https://img.shields.io/badge/Platforms-iOS%2018%2B%20%7C%20macOS%2015%2B-007AFF?logo=apple&logoColor=white)](#requirements)
[![Core ML + Metal](https://img.shields.io/badge/Core%20ML-ANE%20%2B%20GPU%20%2B%20MLState-34C759)](#performance--accuracy)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

`lingbot-map-swift` is a Swift package and ready-to-build iPhone scanner app that turns ordinary tracked RGB camera video into metric 3D rooms and objects — computed 100% on-device with Core ML, Metal, and ARKit. It runs a **custom quantized Core ML conversion** (mixed `int8`/`int4`, 11 grouped stages with `MLState` KV cache, ~684 MB download) of upstream [Robbyant LingBot-Map v1](https://github.com/Robbyant/lingbot-map) (1.2B parameters) natively on Apple Silicon — no LiDAR, no server, and no cloud account. Full conversion scripts are included in `scripts/` to reproduce the bundle from the upstream weights.

> [!NOTE]
> Community project — not affiliated with Robbyant.

---

## What It Does

- **For iOS & macOS developers:** Drop `LingBotMapCore`, `LingBotMapInference`, `LingBotMapCapture`, and `LingBotMapRendering` into your app to add real-time neural depth inference, metric TSDF meshing, normal-mapped USDZ export, 3D Gaussian splatting, and Metal 3D rendering.
- **For iPhone scanning (including non-Pro iPhones without LiDAR):** Build and run `Examples/Scanner` to scan spaces with a live 3D mesh preview, inspect results in **Surface**, **Splats**, or **Points** mode, place scans at real-world scale in **AR Quick Look**, and revisit or share past captures from the on-device **Scan Library**.
- **For 3D, AR & research workflows:** Export floor-aligned, `usdchecker --arkit`-verified **USDZ** (with 2048² color and tangent-space normal maps), **3D Gaussian Splats** (`.splat` and 3DGS `.ply`), high-density vertex-colored **PLY** meshes and point clouds, **OBJ + MTL**, Nerfstudio datasets (`transforms.json`), and deterministic **`.lingbotscan`** recordings for offline Mac replay and LiDAR ground-truth evaluation.

---

## Key Capabilities

- **11-Stage `MLState` Streaming Live Preview** — `StreamingReconstructionEngine` evaluates every incoming camera frame once using persistent Core ML `MLState` KV caches (pinned anchor frame + 12-frame ring buffer with monotonic 3D RoPE up to 256 frames) and hybrid ANE + GPU compute placement (`ImageTokens`, `int8` `ImageAttention`, and `DenseDepth` on Neural Engine; 4-bit `SceneAttention` and `CameraPose` on GPU).
- **Fast Viewfinder Warm-Up & Pipelined Live Mesh** — `prepare()` and `ScanFusion.prepareGPU()` load the Core ML stages and compile Core ML/Metal graphs while framing in the viewfinder (~1 s on cached launch), overlapping live fusion and 3 cm Metal-accelerated TSDF mesh updates with the next frame's inference and skipping stale frames via `StreamingQueue` so fast pans never lag behind.
- **Camera-Only Metric Fusion & Metal Compute TSDF** — Multi-view NCC triangulation recovers real-world metric scale from ARKit poses (no LiDAR required), aligns views with multi-view consensus filtering, and integrates 1.5 cm voxel-hashed TSDF surfaces in Metal compute shaders. Scans scale up to **120 views / 180 seconds** with blur rejection (`SharpnessGate`) and thermal/memory guardrails.
- **Normal-Mapped USDZ & 3D Gaussian Splats** — Concurrently encodes 1024 px HEIC keyframes (with Display P3 → sRGB conversion) for exposure-leveled best-view texturing. A single `finalSurfaces()` pass produces the dense TSDF mesh, a QEM-simplified mesh with baked 2048² color + tangent-space normal maps for USDZ/OBJ and the Metal viewer, and anisotropic 3D Gaussian splats (`.splat` / 3DGS `.ply`).
- **Complete iOS Scanner App** — Interactive on-device model setup (`ModelDownloader` with resumable download, streaming SHA-256 verification, and atomic Core ML compilation), viewfinder-first capture, AR Quick Look placement, and a persistent Scan Library excluded from iCloud backup.
- **Mac Replay & Benchmarking CLI** — `lingbot-replay` replays `.lingbotscan` recordings on Apple Silicon, inspects `MLComputePlan` ANE/GPU/CPU placement, simulates live preview scheduling (`--realtime`), evaluates opt-in `--refine-depth` and `--loop-closure`, exports `.usdz`/`.obj`/`.splat`/`.ply`, and scores accuracy/coverage against offline LiDAR `.depth` ground truth.

---

## Pipeline Overview

```mermaid
flowchart LR
    Cam["RGB Camera + ARKit Pose"] --> Cap["SharpnessGate & FrameSampler\n(Display P3 → sRGB + 1024px HEIC)"]
    Cap --> Inf["Core ML Inference (ANE + GPU)\nLive: 11-stage 224px MLState Streaming\nFinal: Disjoint 392px Detail Pass"]
    Inf --> Fuse["ScanFusion\n(NCC triangulation, alignment,\nmulti-view consensus filter)"]
    Fuse --> TSDF["Metal TSDF + Surface Nets\n(3 cm live mesh · 1.5 cm final mesh)"]
    TSDF --> Surf["finalSurfaces()\nQEM + 2048² Color/Normal Atlas\n& 3D Gaussian Splats"]
    Surf --> Render["PointCloudViewer\n(Normal-Mapped Metal & EWA Splats)"]
    Surf --> Export["USDZ (AR Quick Look) · .splat · OBJ · PLY · .lingbotscan"]
```

1. **Viewfinder warm-up:** Opening the camera initializes ARKit tracking while `prepare()` and `ScanFusion.prepareGPU()` warm up Core ML and Metal shaders.
2. **Live capture:** Tapping **Scan** accepts sharp, well-spaced views (224 px preview, 392 px detail, and 1024 px HEIC keyframes). `StreamingReconstructionEngine` predicts depth per frame while `ScanFusion.addLive()` overlaps fusion and 3 cm live TSDF meshing on the previous frame.
3. **Final detail pass:** Tapping **Stop** runs every view once at 392 px in disjoint 3-view windows, refines scale/alignment across the full scan, and extracts the 1.5 cm Metal TSDF surface.
4. **Surfaces & export:** `finalSurfaces()` builds the dense vertex-colored mesh, a QEM-simplified mesh with baked 2048² color and tangent-space normal maps, and 3D Gaussian splats in one pass — ready for the interactive Metal viewer, AR Quick Look, and Share.

---

## Performance & Accuracy

### On-Device Performance

Measured on a 36-view room scan (**iPhone 16 Pro** Release build and **Apple M3 Mac**, 16 GB; reproducible baseline in [PLAN.md](PLAN.md#10-baseline)):

| Workload | iPhone 16 Pro | Apple M3 Mac | Notes |
|---|---:|---:|---|
| **Viewfinder warm-up (`prepare()`)** | **0.98 s** *(cached)* | **0.95 s** | Loads 11 stages (`309 ms`) + compiles Core ML graph (`674 ms`); first launch after install ~10.5 s |
| **Live 224 px `MLState` streaming** | **398–451 ms/frame (2.3 fps)** | **313–385 ms/frame (2.6–3.2 fps)** | 11 grouped stages, 12-frame KV cache, `2.1–2.3 GB` free RAM, `thermal nominal` on iPhone |
| **Compute to first live 3D mesh** | **~1.4 s** | **~0.9 s** | First 3 views after tapping Scan (`5.7k` tris) |
| **Live fusion + 3 cm Metal TSDF mesh** | **34–73 ms** *(median 55 ms)* | **7–27 ms** | Overlapped with next frame's inference |
| **36-view 392 px detail pass** | **38.6 s** (`6.1–6.6 s`/batch) | **22.9–23.6 s** | Disjoint 3-view windows, `1.34 GB` free RAM, `thermal nominal` on iPhone |
| **1.5 cm Metal TSDF mesh** | **0.27 s** (`145k` tris) | **0.13 s** (`143k` tris) | Consensus-filtered; GPU integration |
| **Atlas + Normal Map + Splats + USDZ** | **1.11 s** *(`finalSurfaces`)* | **0.57 s** *(atlas)* + **0.45 s** *(USDZ)* | `9.2 MB` normal-mapped `.usdz` (`usdchecker --arkit` pass), `3.6 MB` `.splat` (`113k` splats) |
| **Scan limits** | **Up to 120 views / 180 s** | — | Automatic blur, thermal, and memory guardrails |

### Geometric Accuracy

- **ARKitScenes laser-aligned reference rooms** (`41069021`, `41069048`, `41142278`, 36 views, 392 px detail + 1.5 cm Metal TSDF): **`0.7–1.2 cm`** median mesh error and **`84–97%`** LiDAR coverage within 5 cm (`0.6–1.0 cm` / `87–98%` point cloud).
- **Camera-only handheld iPhone captures** (evaluated offline against iPhone Pro LiDAR `.depth` ground truth): **`1.2%–2.2%`** per-view neural depth error relative to LiDAR, with absolute world scale governed by live camera-only ARKit VIO (~4–8% typical scale variance without LiDAR).

---

## Package Products

| Product | What it provides | Platforms |
|---|---|---|
| `LingBotMapCore` | `SceneMapper`, `ScanFusion`, `FrameWindows`, `StreamingQueue`, Metal/CPU `TSDFVolume`, `MeshSimplifier`, `BestViewSampler`, `TextureAtlasBuilder`, `USDZExport`, `GaussianSplatCloud`, opt-in `DepthRefinement` & `LoopClosure`, `.lingbotscan` & `.depth` codecs | iOS 18+, macOS 15+ |
| `LingBotMapInference` | `StreamingReconstructionEngine` (11-stage `MLState` live streaming), `ReconstructionEngine` (392 px detail pass), `PreparationMetrics`, `InferenceMetrics`, `ModelDownloader`, `MLComputePlan` reporting | iOS 18+, macOS 15+ |
| `LingBotMapCapture` | `FrameSampler` (Display P3 → sRGB, 1024 px HEIC keyframes, offline depth sampling), `SharpnessGate`, `BlackFrameMonitor`, `VideoRecorder` | iOS 26+, macOS 26+ for `CVReadOnlyPixelBuffer` sampling; iOS 18+ / macOS 15+ otherwise |
| `LingBotMapRendering` | `PointCloudViewer` — SwiftUI Metal renderer for normal-mapped textured meshes, EWA 3D Gaussian splats, and point clouds | iOS 18+ |
| `lingbot-replay` | macOS CLI for offline replay, `--streaming --prepare`, `--realtime`, `--compute-plan`, `--mesh`, `--usdz`, `--obj`, `--splat`, `--refine-depth`, `--loop-closure`, and LiDAR GT evaluation | macOS 15+ |

---

## Requirements

- **Xcode 26.2+** and **Swift 6.2**
- **Swift Package:** iOS 18+ / macOS 15+ (`FrameSampler` uses `CVReadOnlyPixelBuffer`, requiring iOS 26+ / macOS 26+)
- **Example Scanner App:** iOS 26+ on an iPhone with `ARWorldTrackingConfiguration` (tested on iPhone 16 and iPhone 16 Pro — no LiDAR required)
- **Core ML Model:** One ~865 MB download (`LingBotMapV1` — LingBot-Map v1 split into 11 Core ML stages for on-device memory and ANE/GPU routing, sharing a single set of weights across live 224 px streaming and 392 px detail; kept out of git)

---

## Quick Start (Swift Package)

Add `lingbot-map-swift` in Xcode (**File › Add Package Dependencies**) or in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/jessedi0n/lingbot-map-swift", from: "1.0.0"),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "LingBotMapCore", package: "lingbot-map-swift"),
        .product(name: "LingBotMapInference", package: "lingbot-map-swift"),
        .product(name: "LingBotMapCapture", package: "lingbot-map-swift"),
        .product(name: "LingBotMapRendering", package: "lingbot-map-swift"),
    ]),
]
```

### 1. Convert ARKit Frames into Metric Views

```swift
import ARKit
import LingBotMapCapture
import LingBotMapCore

struct ViewMaker {
    var mapper = SceneMapper()   // Call mapper.reset() when tracking restarts.
    let sampler = FrameSampler()

    /// `rotation` is ARSession.viewRotationAngle (90 for portrait iPhone).
    mutating func sample(
        from frame: ARFrame, id: Int, rotation: Double
    ) async throws -> (preview: ScanFrame, detail: ScanFrame, keyframe: KeyframeImage?) {
        let image = CVReadOnlyPixelBuffer(unsafeBuffer: frame.capturedImage)
        let size = frame.camera.imageResolution
        let placement = mapper.place(
            cameraTransform: frame.camera.transform,
            intrinsics: frame.camera.intrinsics,
            imageSize: SIMD2(Float(size.width), Float(size.height)),
            rotationDegrees: rotation
        )
        async let previewRGB = sampler.sample(image, orientation: placement.orientation)
        async let detailRGB = sampler.sample(image, orientation: placement.orientation, side: ModelInput.detailSide)
        async let keyframe = try? sampler.sampleKeyframe(image, frameID: id, orientation: placement.orientation)

        let preview = ScanFrame(
            id: id, rgb: try await previewRGB,
            transform: placement.transform, intrinsics: placement.intrinsics
        )
        let detail = preview.resized(rgb: try await detailRGB, side: ModelInput.detailSide)
        return (preview, detail, await keyframe)
    }
}
```

### 2. Warm Up, Stream Live 3D Meshes, and Export USDZ + Splats

```swift
import LingBotMapCore
import LingBotMapInference

// Warm up while the viewfinder opens (~1 s cached on iPhone 16 Pro)
ScanFusion.prepareGPU()
let stream = StreamingReconstructionEngine()
_ = try await stream.prepare()

// Live streaming capture: process each frame once and update the live 3 cm mesh
let live = ScanFusion()
var recentFrames: [ScanFrame] = []
var recentDepths: [DepthObservation] = []

for frame in incomingPreviewViews {
    await live.addImage(frame)
    let depth = try await stream.observe(frame: frame.rgb)
    recentFrames.append(frame)
    recentDepths.append(depth)
    if recentFrames.count >= ModelInput.framesPerWindow {
        let result = try await live.addLive(
            frames: Array(recentFrames.suffix(ModelInput.framesPerWindow)),
            depth: Array(recentDepths.suffix(ModelInput.framesPerWindow))
        )
        // Render result.mesh (and result.preview) in PointCloudViewer
    }
}
await stream.releaseModels()

// Final 392 px detail pass + normal-mapped USDZ, OBJ, PLY, and 3D Gaussian Splats
let engine = ReconstructionEngine()
let detail = ScanFusion()
let windows = FrameWindows.disjoint(detailViews)
for batchStart in stride(from: 0, to: windows.count, by: 2) {
    let batch = Array(windows[batchStart..<min(batchStart + 2, windows.count)])
    let depths = try await engine.observe(windows: batch.map { $0.map(\.rgb) }, side: ModelInput.detailSide)
    for (frames, depth) in zip(batch, depths) {
        try await detail.register(frames: frames, depth: depth)
    }
}
await engine.releaseModels()

_ = try await detail.refine()
let (denseMesh, textured, splats) = try await detail.finalSurfaces(keyframes: keyframes)
try textured.writeUSDZ(to: usdzURL)                // AR Quick Look ready (color + normal map)
try textured.writeOBJ(to: objURL)                  // OBJ + MTL + 2048² PNG maps
try splats.splatData().write(to: splatURL)         // 3D Gaussian Splats (.splat)
try denseMesh.plyData().write(to: meshPLYURL)      // High-density vertex-colored PLY
```

See [ScanSession.swift](Examples/Scanner/App/Scan/ScanSession.swift) for the full production implementation including viewfinder lifecycle, pipelined fusion, `StreamingQueue`, thermal/memory guardrails, and background handling.

---

## Get the Model

Model weights stay out of git. LingBot-Map v1 (1.2B parameters) is packaged as **one ~865 MB Core ML bundle** (`LingBotMapV1`) — split internally into 11 stages for iPhone memory limits and ANE/GPU routing, with a single shared set of weights powering both live 224 px streaming and the 392 px detail pass.

You don't need to download anything manually if you're running the Scanner app — it downloads and compiles `LingBotMapV1.zip` once on first launch via `ModelDownloader`. To bundle it directly into Xcode or use `lingbot-replay` on your Mac, fetch it with:

```sh
scripts/fetch_models.sh
```

<details>
<summary>Convert locally from the PyTorch checkpoint (optional)</summary>

If you prefer to build `LingBotMapV1` locally from the upstream checkpoint on Apple Silicon with [`uv`](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Robbyant/lingbot-map.git ModelCache/upstream-v1
git -C ModelCache/upstream-v1 checkout 0d9b790b395b7aa09860e9b4c08d8b46cf7620fe
mkdir -p ModelCache
curl -fL 'https://huggingface.co/robbyant/lingbot-map/resolve/e8984048a940fbdfa19909f8cc0c0ad834c1ee5a/lingbot-map.pt' \
    -o ModelCache/lingbot-map.pt

# 1. Export the 224 px MLState streaming graph (12-frame KV cache, monotonic 3D RoPE)
uv run scripts/export_streaming.py --upstream ModelCache/upstream-v1 \
    --checkpoint ModelCache/lingbot-map.pt --output ModelCache/models-stream-224 --side 224 --max-frames 12 --max-positions 256

# 2. Export the 392 px 3-view detail graph (int8 ANE encoder + int4 scene attention)
uv run scripts/export_reconstruction.py --upstream ModelCache/upstream-v1 \
    --checkpoint ModelCache/lingbot-map.pt --output ModelCache/models-detail-392 --side 392 --bits 4 --encoder-bits 8

# 3. Merge both graphs into one weight-sharing bundle (~865 MB)
uv run scripts/merge_reconstruction.py --stream ModelCache/models-stream-224 \
    --detail ModelCache/models-detail-392 --output Examples/Scanner/App/LingBotMapV1
```

</details>

---

## Run the Example Scanner

1. Open `Examples/Scanner/Scanner.xcodeproj`, choose your Signing Team, and set your bundle identifier.
2. Build and run the `Scanner` scheme on an iPhone in **Release** configuration (Debug builds run much slower). On first launch, the app downloads the ~865 MB Core ML model once (or run `scripts/fetch_models.sh` beforehand to bundle it directly in the app).

Workflow on device:
1. Tap **Open Camera** to enter the viewfinder — ARKit locks tracking while the live 3D engine warms up (**3D Ready** lights up in ~1 s on cached launches).
2. Tap **Scan** and walk slowly sideways around the space (up to 120 views / 180 s) while watching the live 3D mesh grow.
3. Tap **Stop** to run the 392 px detail pass, inspect **Surface**, **Splats**, or **Points**, tap **View in AR** to place the normal-mapped USDZ in AR Quick Look, or share/reopen any capture anytime from **Saved Scans**.

---

## Mac Replay & Developer Tools

Replay any `.lingbotscan` recording on Apple Silicon to export assets or benchmark changes on identical inputs:

```sh
# Full detail pass with 1.5 cm Metal TSDF mesh, normal-mapped USDZ, and Gaussian splats
swift run -c release lingbot-replay ~/Downloads/Scan.lingbotscan \
    --models Examples/Scanner/App/LingBotMapV1 --gpu --mesh \
    --usdz scan.usdz --splat scan.splat

# 11-stage MLState streaming-only replay with warm-up
swift run -c release lingbot-replay ~/Downloads/Scan.lingbotscan \
    --models Examples/Scanner/App/LingBotMapV1 --gpu --streaming --prepare --mesh

# Inspect per-stage ANE / GPU / CPU placement via MLComputePlan
swift run -c release lingbot-replay \
    --models Examples/Scanner/App/LingBotMapV1 --gpu --compute-plan
```

If a matching `<name>.depth` LiDAR ground-truth sidecar sits next to `<name>.lingbotscan` (generated by `scripts/arkitscenes_to_lingbotscan.py` or the `#if DEBUG` **Record LiDAR Ground Truth** toggle on a LiDAR-equipped iPhone Pro), `lingbot-replay` automatically evaluates surface accuracy, completeness, and per-view depth error.

Export a `.lingbotscan` recording to a Nerfstudio-style image + `transforms.json` dataset:

```sh
uv run scripts/export_scan_dataset.py ~/Downloads/Scan.lingbotscan /tmp/scan-dataset
```

---

## Tests

Unit tests run on macOS without the model or a physical device:

```sh
swift test -c release
uv run --with pillow --with numpy --with scipy python -m unittest discover -s Tests/Scripts -v
```

For repeatable on-device timing without opening the camera, launch `Scanner` with `--sample-scan --prepare --long` (requires `DEBUG` compilation condition; use a Release build with `SWIFT_ACTIVE_COMPILATION_CONDITIONS='$(inherited) DEBUG'` for accurate numbers).

---

## Repository Layout

```
Package.swift
Sources/
  LingBotMapCore/        SceneMapper, ScanFusion, FrameWindows/StreamingQueue, Metal & CPU TSDFVolume,
                         MeshSimplifier, BestViewSampler, TextureAtlas, USDZExport, GaussianSplats,
                         DepthRefinement, PoseGraph, LoopClosure, ScanRecording, GroundTruthDepth
  LingBotMapInference/   StreamingReconstructionEngine (MLState), ReconstructionEngine,
                         PreparationMetrics, InferenceMetrics, ModelDownloader, ComputePlanReport
  LingBotMapCapture/     FrameSampler (Display P3 LUT, HEIC keyframes, offline depth), SharpnessGate,
                         BlackFrameMonitor, VideoRecorder
  LingBotMapRendering/   Normal-mapped Metal surface, EWA Gaussian splat, and point-cloud SwiftUI viewer
  lingbot-replay/        macOS replay, streaming, realtime preview, compute-plan, and LiDAR GT CLI
Tests/                   Swift Testing suites (Core, Capture, Inference) + Python script tests
Examples/Scanner/        iPhone scanner app (viewfinder warm-up, AR Quick Look, Scan Library, ModelSetup)
scripts/                 Core ML export (multifunction & MLState streaming), merge, dataset & ARKitScenes scripts
PLAN.md                  Architecture, goals, post-1.0 roadmap, and 1.0 benchmark baseline
```

---

## License & Citation

Released under the [Apache License 2.0](LICENSE). The Core ML model is converted from [Robbyant LingBot-Map v1](https://huggingface.co/robbyant/lingbot-map) (Apache 2.0, see [LICENSE-LingBot-Map.txt](LICENSE-LingBot-Map.txt) and [NOTICE](NOTICE)).

If you use this project in research, please cite the LingBot-Map paper: [arXiv:2604.14141](https://arxiv.org/abs/2604.14141).

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [PLAN.md](PLAN.md).
