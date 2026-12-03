# Contributing

Thanks for helping. This project shows what an iPhone camera alone can do for 3D scanning, so contributions that make scans faster, more accurate, or nicer to use are especially welcome.

## Get started

1. Follow [Get the model](README.md#get-the-model) and [Run the example scanner](README.md#run-the-example-scanner).
2. Read [PLAN.md](PLAN.md): it explains the goals, the roadmap, and how we measure.
3. Run the test suites on a Mac from the repository root:
   - `swift test -c release`
   - `uv run --with pillow --with numpy --with scipy python -m unittest discover -s Tests/Scripts -v`

Look for open issues, or pick an item from the roadmap and open an issue to say you're on it.

## Workflow

- `main` always builds and passes its tests.
- Work on a short-lived branch, such as `feature/live-mesh` or `fix/camera-stall`.
- Open a pull request early if you'd like feedback. Pull requests are squash-merged, so the commits on your branch can be as messy as you like.

## Commit messages and pull request titles

Use `type(scope): summary` in the imperative mood. The pull request title becomes the commit on `main`.

```
feat(core): fuse a live TSDF mesh during the scan
fix(scanner): wait for model release before preloading
perf(inference): copy contiguous taps in bulk
docs: explain the reference benchmark
```

| Type | Use for |
|---|---|
| `feat` | New capability |
| `fix` | Bug fix |
| `perf` | Faster or leaner, same results |
| `refactor` | Restructuring without behavior changes |
| `test` | Tests only |
| `docs` | Documentation only |
| `chore` | Build, tooling, housekeeping |

Scopes: `core`, `inference`, `capture`, `rendering`, `replay`, `scanner`, `scripts`, `docs`. Leave the scope out when a change spans several.

## Measure speed and quality changes

Anything that can change scan results or speed needs before and after numbers. This includes fusion, triangulation, meshing, inference, and frame selection.

- **Accuracy:** run `lingbot-replay` on the three reference rooms in [PLAN.md](PLAN.md) (and, if testing real handheld captures, any `.lingbotscan` + `.depth` LiDAR ground-truth sidecar recorded with the `#if DEBUG` toggle) and paste the summary lines. For a small, low-risk change, one reference room plus a note on why is fine.
- **Speed on device:** use the `--sample-scan --prepare --long` launch arguments in a Release build (with `SWIFT_ACTIVE_COMPILATION_CONDITIONS='$(inherited) DEBUG'`) on an iPhone and paste the timings.
- Changes within ±0.05 cm median error and ±0.5 points of coverage count as noise. A larger regression on any room needs a written reason.

Pure refactors and documentation don't need numbers. Say "no behavior change" in the pull request instead.

## Code style

- Swift 6 with strict concurrency. Prefer clear names over comments, and comment the why rather than the what.
- Reusable code belongs in the package (`Sources/`), with a small documented public API and tests that run on a Mac. Keep the scanner in `Examples/Scanner` a readable example.
- Follow the surrounding code. `.editorconfig` covers indentation.
- Don't commit models, checkpoints, datasets, or build output.

## Licensing

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE). Don't add code, models, or data under incompatible licenses. LingBot-Map 2.0 weights (CC BY-NC 4.0) and ARKitScenes data (research only) must stay out of the repository.
