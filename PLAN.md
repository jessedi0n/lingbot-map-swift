# Project Plan

This document is for both contributors and coding agents. It describes the project's goals, the **1.0 architecture**, how we measure changes without regressing scan quality, and the **post-1.0 roadmap**. Update it whenever a milestone lands or a measurement changes a decision.

## Goal

Show what a single iPhone camera can do: live, accurate 3D scans of real spaces, computed entirely on the device, with no LiDAR, no server, and no cloud account.

We want results that hold up next to the upstream GPU demos at interactive latency:

| Target | 1.0 Status (iPhone 16 Pro) | Long-Term Goal |
|---|---|---|
| Live preview update per new view | **0.40–0.45 s** (`2.3 fps`, 11-stage `MLState` streaming; `0.98 s` cached viewfinder warm-up, `~1.4 s` to first live mesh) | **Met** (`< 0.5 s`, with instant ARKit feature feedback in between) |
| Final detailed scan, 36 views | **38.6 s** (`1.34 GB` free RAM, `thermal nominal`) | `< 30 s` |
| Median surface error on reference rooms | **0.6–1.0 cm** (points), **0.7–1.2 cm** (1.5 cm Metal TSDF mesh) | `< 1 cm` on every reference room |
| Surface coverage within 5 cm | **87–98%** (points), **84–97%** (1.5 cm Metal TSDF mesh) | `> 90%` on every reference room |

## Principles

- **Camera only.** The app uses the RGB camera and ARKit motion tracking, which every recent iPhone has. LiDAR may appear only as ground truth in offline tests.
- **On device.** No network calls during a scan. Models bundle with the app or download once on device.
- **Measured, not guessed.** Every speed or quality change comes with before and after numbers from the tools below. A change that wins on one room and loses on others is not a win.
- **Fast by default.** The default configuration is the one we ship and demo. Slower or experimental paths stay behind options.
- **Clean and reusable.** Reusable work belongs in the Swift package (`Sources/`). The scanner app in `Examples/Scanner` stays a small, readable example.
- **Licenses stay clear.** Code is Apache 2.0. The bundled model is LingBot-Map v1 (Apache 2.0). LingBot-Map 2.0 weights are CC BY-NC 4.0 and may only be an optional, separately downloaded model. ARKitScenes data is research-only and never enters the repository.

## Architecture (1.0)

1. **Viewfinder warm-up.** Opening the camera starts `ARWorldTrackingConfiguration` while `StreamingReconstructionEngine.prepare()` and `ScanFusion.prepareGPU()` preload models, compile Core ML graphs, and warm Metal compute pipelines in the background (`0.98 s` on cached launches). Instant ARKit feature points (`FeaturePointPreview`) give immediate spatial feedback before the first live mesh arrives.
2. **Capture & view selection.** During a scan (up to **120 views or 180 seconds**, with `SharpnessGate` blur rejection plus automatic thermal and memory guardrails), each accepted view is center-cropped and color-converted (`FrameSampler`, Display P3 → sRGB) into three artifacts: a `224 × 224` live preview tensor, a `392 × 392` detail tensor, and a `1024 × 1024` HEIC keyframe for texturing.
3. **11-stage `MLState` live streaming.** `StreamingReconstructionEngine` evaluates each incoming 224 px frame once using persistent Core ML `MLState` KV caches (pinned anchor frame + 12-frame ring buffer with monotonic 3D RoPE up to 256 frames) and hybrid compute placement (`ImageTokens`, `int8` `ImageAttention`, and `DenseDepth` on the Neural Engine; 4-bit grouped `SceneAttention` and `CameraPose` on the GPU). `StreamingQueue` skips stale intermediate frames during fast pans while preserving them as triangulation partners (`ScanFusion.addImage`).
4. **Overlapped live fusion & Metal TSDF.** `ScanFusion.addLive()` overlaps with the next frame's inference. Multi-view NCC triangulation (`DepthAnchors`) recovers metric scale from ARKit poses, fits per-view scale/shift/tilt (`DepthCorrection`), filters contradicting depth via multi-view consensus, and updates a 3 cm voxel-hashed Metal TSDF surface-nets mesh (`MetalTSDFVolume`) in `34–73 ms` per frame.
5. **Final 392 px detail pass & surfaces.** When the user taps **Stop**, `ReconstructionEngine` runs every view once at 392 px in disjoint 3-view windows (`FrameWindows.disjoint`), `ScanFusion.refine()` aligns the full scan, and `ScanFusion.finalSurfaces(keyframes:)` produces in one pass (`1.11 s` on iPhone 16 Pro):
   - a consensus-filtered **1.5 cm Metal TSDF mesh** (`TSDFVolume` / `MetalTSDFVolume`),
   - a QEM-simplified mesh (`MeshSimplifier`) with exposure-leveled best-view **2048² color and tangent-space normal maps** (`BestViewSampler`, `TextureAtlasBuilder`), and
   - anisotropic **3D Gaussian splats** (`GaussianSplatCloud`).
6. **Viewing, AR & export.** `PointCloudViewer` (`LingBotMapRendering`) renders normal-mapped textured meshes, EWA 3D Gaussian splats, and vertex-colored point clouds on Metal. Scans open at real-world scale in **AR Quick Look** (`USDZExport`, verified with `usdchecker --arkit`), persist in the on-device **Scan Library** (`ScanLibrary`), and export as `.usdz`, `.obj` + `.mtl`, `.splat`, 3DGS `.ply`, dense mesh/point `.ply`, `.mov` video, and `.lingbotscan` recordings.

Known structural limits in 1.0:

- The square crop drops roughly a quarter of each 4:3 camera frame.
- Live handheld ARKit VIO introduces `~4–8%` translation scale variance across real-world captures (neural depth itself measures `1.2%–2.2%` per-view error against iPhone Pro LiDAR ground truth).
- The final 392 px detail pass runs in batched disjoint 3-view windows (`38.6 s` for 36 views on iPhone 16 Pro), as per-frame 392 px KV-cache streaming is memory-bandwidth bound.
- Opt-in `--loop-closure` (scale-safe SE(3) pose graph) and `--refine-depth` (multi-view bilateral depth refinement) are implemented and available in `LingBotMapCore` and `lingbot-replay`, but remain opt-in pending broader validation on long, drifting real-world scans.

Key files:

| File | Role |
|---|---|
| `Examples/Scanner/App/Scan/ScanSession.swift` | Capture loop, viewfinder warm-up, view selection, pipelined live streaming, final pass |
| `Examples/Scanner/App/Support/ModelSetup.swift`, `ScanLibrary.swift` | On-device model download UI and persistent Scan Library storage |
| `Sources/LingBotMapCapture/FrameSampler.swift`, `FrameSharpness.swift` | Display P3 → sRGB sampling, 1024 px HEIC keyframes, offline depth sampling, `SharpnessGate` |
| `Sources/LingBotMapCore/FrameWindows.swift` | Disjoint/overlapping 3-view windows and `StreamingQueue` live frame scheduler |
| `Sources/LingBotMapCore/SceneMapper.swift`, `DepthAnchors.swift`, `DepthCorrection.swift` | Gravity-aligned ARKit placement, multi-view NCC triangulation, per-view metric scale/shift/tilt fit |
| `Sources/LingBotMapCore/ScanFusion.swift`, `TSDFVolume.swift`, `MetalTSDFVolume.swift` | Registration, consensus filtering, CPU and Metal compute voxel-hashed TSDF + surface nets |
| `Sources/LingBotMapCore/MeshSimplifier.swift`, `BestViewSampler.swift`, `TextureAtlas.swift` | QEM decimation, exposure-leveled best-view sampling, 2048² color and normal map baking |
| `Sources/LingBotMapCore/USDZExport.swift`, `GaussianSplats.swift`, `PLYExport.swift` | Floor-aligned ARKit USDZ, OBJ/MTL, `.splat`/3DGS `.ply`, and vertex-colored PLY exporters |
| `Sources/LingBotMapCore/LoopClosure.swift`, `PoseGraph.swift`, `DepthRefinement.swift` | Opt-in scale-safe visual loop closure, SE(3) pose-graph relaxation, and depth refinement |
| `Sources/LingBotMapCore/ScanRecording.swift`, `GroundTruthDepth.swift` | Deterministic `.lingbotscan` recordings and offline `.depth` LiDAR ground-truth sidecars |
| `Sources/LingBotMapInference/StreamingReconstructionEngine.swift`, `ReconstructionEngine.swift` | 11-stage `MLState` streaming engine, multifunction 224/392 px engine, `prepare()` warm-up |
| `Sources/LingBotMapInference/ModelDownloader.swift`, `ComputePlanReport.swift` | Resumable model download with SHA-256 verification and `MLComputePlan` ANE/GPU/CPU reporting |
| `Sources/LingBotMapRendering/PointCloudRenderer.swift`, `Shaders.swift`, `PointCloudViewer.swift` | Metal normal-mapped surface, EWA Gaussian splat, and point-cloud SwiftUI viewer |
| `Sources/lingbot-replay/` | Mac replay, streaming, realtime simulator, export, and LiDAR ground-truth evaluation CLI |
| `scripts/export_streaming.py`, `scripts/export_reconstruction.py`, `scripts/merge_reconstruction.py` | Core ML model exporters (11-stage `MLState` streaming and multifunction 224/392 px packs) |

## Measurement tools

Use these for every change that can affect speed or scan quality. Paste the before and after numbers into the pull request.

| Tool | What it measures | How |
|---|---|---|
| `swift test -c release` | Fusion on synthetic rooms, orientation, frame conversion, atlas/USDZ/splat codecs, loop closure | Mac, seconds, no models needed |
| `uv run --with pillow --with numpy --with scipy python -m unittest discover -s Tests/Scripts -v` | Dataset and ARKitScenes converter script unit tests | Mac, seconds |
| `lingbot-replay` | Per-stage inference time, `MLComputePlan` placement, registration diagnostics, accuracy and completeness against LiDAR | Mac, needs models and a `.lingbotscan` recording |
| `scripts/arkitscenes_to_lingbotscan.py` | Converts ARKitScenes captures into `.lingbotscan` + `.depth` LiDAR ground truth | Keep converted scenes outside the repository |
| **Record LiDAR Ground Truth** (`#if DEBUG`) | Records an offline `.depth` sidecar alongside real iPhone Pro captures (never fed to reconstruction) | Toggle in Debug/benchmark Scanner builds on a LiDAR iPhone Pro |
| `--sample-scan` (`--prepare`, `--long`, `-computeUnits`) | Repeatable on-device timing per stage, warm-up, live streaming, final pass, RAM, and thermal state | `#if DEBUG`; build Release with `SWIFT_ACTIVE_COMPILATION_CONDITIONS='$(inherited) DEBUG'` |
| Scan Recording share + Replay Saved Recording | Real captures from the app, replayable on Mac or another iPhone on identical inputs | Share or import `.lingbotscan` in the scanner app |

Reference test set: ARKitScenes validation captures `41069021`, `41069048`, and `41142278`, first 36 views each. Baseline numbers live in [1.0 Baseline](#10-baseline).

Reference benchmark, end to end:

1. Download the `vga_wide`, `vga_wide_intrinsics`, and `lowres_depth` zips and `lowres_wide.traj` of each capture (for example with ARKitScenes' `download_data.py`, `raw` dataset, `Validation` split). The zips can stay zipped. Each capture is about 2.5 GB.
2. Convert it outside the repository: `uv run scripts/arkitscenes_to_lingbotscan.py <capture folder> --output ~/Datasets/lingbot/<id>.lingbotscan`. This also writes `<id>.depth` with the LiDAR ground truth.
3. Replay with the same compute units as the app: `swift run -c release lingbot-replay ~/Datasets/lingbot/<id>.lingbotscan --models Examples/Scanner/App/LingBotMapV1 --gpu --mesh`.

Useful `lingbot-replay` flags: `--streaming` (with `--prepare` to time warm-up) runs the 11-stage `MLState` streaming engine; `--preview-only` skips the final pass; `--overlapping` runs overlapping 392 px final windows for comparison; `--mesh` (optionally with repeated `--voxel <meters>`) evaluates the final TSDF mesh; `--live-mesh` times incremental live mesh updates; `--compare-tsdf` compares CPU and Metal TSDF backends; `--usdz`, `--obj`, `--splat`, `--gs-ply`, and `--simplify` export surfaces; `--compute-plan` dumps per-stage ANE/GPU/CPU placement; `--refine-depth` and `--loop-closure` exercise opt-in post-processing; `--realtime` simulates live preview scheduling on a phone clock.

Treat changes within ±0.05 cm median error and ±0.5 percentage points of coverage as noise. A regression beyond that on any reference room blocks a change unless the trade-off is written down here.

## Roadmap

### Shipped in 1.0

- **Single 11-stage Core ML model (`LingBotMapV1`, ~865 MB):** Combines 224 px `MLState` live streaming (`stream`, `maxFrames=12`, monotonic 3D RoPE up to 256 frames) and 392 px 3-view batched detail (`detail`) in one multifunction package with shared weights, hybrid ANE `int8` encoder + GPU 4-bit scene attention, `prepare()` viewfinder warm-up, `StreamingQueue`, and overlapped live fusion (`0.40–0.45 s/frame` on iPhone 16 Pro).
- **Disjoint 392 px final detail pass** with consensus-filtered **Metal compute TSDF** (`1.5 cm` final / `3 cm` live), scaling up to 120 views / 180 s with `SharpnessGate` and thermal/memory guardrails.
- **High-resolution texturing, USDZ & 3D Gaussian Splats:** Display P3 → sRGB 1024 px HEIC keyframes, exposure-leveled best-view 2048² color + tangent-space normal maps, QEM simplification, `usdchecker --arkit`-verified USDZ, OBJ/MTL, `.splat`/3DGS `.ply`, and normal-mapped Metal + EWA splat rendering.
- **Complete Scanner app & open-source infrastructure:** Viewfinder-first capture, AR Quick Look, Scan Library, resumable `ModelDownloader`, offline `.depth` LiDAR GT recording (`#if DEBUG`), `lingbot-replay` CLI, and GitHub Actions CI (`macos-26`).

### Post-1.0 Roadmap

Work roughly top to bottom. Each item states a hypothesis and measurable acceptance bar.

#### 1. Faster 392 px final detail pass (`< 30 s` on iPhone 16 Pro)

- Explore deeper scene-attention block grouping, quantization, and ANE placement to cut the 36-view 392 px detail pass from `38.6 s` below `30 s` while staying within iPhone memory and thermal budgets.
- **Done when:** 36-view final pass finishes in `≤ 30 s` on iPhone 16 Pro (`thermalState < .critical`), with no accuracy or coverage regression beyond noise on the three ARKitScenes rooms.

#### 2. Non-square camera input (`4:3` / `16:9`)

- Export models that ingest the native `4:3` or `16:9` camera aspect ratio instead of center-cropping to a square, recovering the ~25% of pixels currently discarded on every view.
- **Done when:** Coverage improves or fewer views are needed for equal coverage on all three reference rooms, without increasing per-frame latency or regressing accuracy beyond noise.

#### 3. Quantitative texture evaluation & photometric refinement

- Add `lingbot-replay --texture-eval` (holding out every 4th view, rendering the textured mesh unlit at held-out poses, and reporting sharpness ratio, saturation ratio, downsampled ΔE, and aligned SSIM against full-resolution photos).
- Use the baseline to evaluate seam blending, specular rejection, and per-view white-balance/exposure refinement across long rooms.
- **Done when:** Sharpness and color metrics improve on all three reference rooms with unchanged geometry metrics and 36-view USDZ exports staying well under 50 MB.

#### 4. Validated loop closure & multi-view depth refinement as defaults

- Collect long, closed-loop real-world `.lingbotscan` + `.depth` recordings with measurable VIO drift to validate `--loop-closure` (including scale-aware drift handling) and `--refine-depth` before considering either for the default pipeline.
- **Done when:** Enabling the feature improves accuracy on drifting multi-loop real-world captures while causing zero regression on the three ARKitScenes reference rooms and short live GT captures.

#### 5. Pluggable model backends & optional LingBot-Map 2.0

- Abstract the model manifest so apps can load alternative checkpoints without recompiling, keeping Apache 2.0 LingBot-Map v1 as the default and offering LingBot-Map 2.0 (DINOv3, 512×288, 64-frame causal memory, CC BY-NC 4.0) strictly as an optional user-initiated download.
- Long term, explore a distilled student model for 5+ fps live preview while keeping the full model for the detail pass.
- **Done when:** Apache 2.0 v1 remains the default bundle, an optional model loads cleanly from downloaded storage, and CC BY-NC 4.0 weights stay strictly separated from the repository and default bundle.

#### 6. DocC documentation

- Add a DocC catalog for `LingBotMapCore`, `LingBotMapInference`, `LingBotMapCapture`, and `LingBotMapRendering` with tutorials built on top of the existing public doc comments.

## 1.0 Baseline

Reproducible reference metrics for 1.0. New PRs that change inference, fusion, triangulation, or meshing should report before/after numbers against these baselines in the pull request description.

### ARKitScenes Reference Rooms (36 views, 392 px detail)

Measured with `lingbot-replay --gpu --mesh` (disjoint 3-view 392 px detail windows, 1.5 cm Metal TSDF). Accuracy is the median distance from reconstructed geometry to LiDAR ground truth; coverage is the share of LiDAR surface within 5 cm.

| Room | Point cloud error / coverage (≤ 5 cm) | 1.5 cm Metal TSDF mesh error / coverage (≤ 5 cm) |
|---|---:|---:|
| `41069021` | `1.0 cm` / `87%` | `1.1 cm` / `84%` |
| `41069048` | `1.0 cm` / `92%` | `1.2 cm` / `90%` |
| `41142278` | `0.6 cm` / `98%` | `0.7 cm` / `97%` |

### On-Device Timing (36-view scan, Release build)

| Stage | iPhone 16 Pro | Apple M3 Mac |
|---|---:|---:|
| Viewfinder warm-up (`prepare()`, cached) | `0.98 s` | `0.95 s` |
| Live 224 px `MLState` streaming (11 stages, `maxFrames=12`) | `398–451 ms/frame` (`2.3 fps`) | `313–385 ms/frame` (`2.6–3.2 fps`) |
| Compute to first live 3 cm mesh (views 0–2) | `~1.4 s` | `~0.9 s` |
| Live fusion + 3 cm Metal TSDF update (overlapped) | `34–73 ms` (median `55 ms`) | `7–27 ms` |
| 36-view 392 px detail pass (disjoint windows) | `38.6 s` (`1.34 GB` free, `nominal`) | `22.9–23.6 s` |
| 1.5 cm Metal TSDF mesh extraction | `0.27 s` | `0.13 s` |
| `finalSurfaces` (dense + QEM + 2048² color/normal atlas + splats) | `1.11 s` | `0.57 s` (atlas) + `0.45 s` (USDZ) |
