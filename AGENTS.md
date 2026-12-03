# Agent instructions

Instructions for AI coding agents working in this repository. Human contributors can read [CONTRIBUTING.md](CONTRIBUTING.md) instead.

- Read [PLAN.md](PLAN.md) before starting. It has the goals, the roadmap, the measurement tools, and the key files.
- Keep changes focused on the task. Don't reformat or rename unrelated code.
- **Don't change results without measuring.** Thresholds, constants, and algorithms in fusion, triangulation, meshing, inference, and frame selection affect scan quality. Run `lingbot-replay` on the reference rooms before and after, and report the numbers. When you can't measure, propose the change instead of making it.
- Never invent or edit measured numbers in PLAN.md or README.md. Report before/after measurements in your summary or pull request (and keep detailed local experiment logs in gitignored `*.local.md` files).
- Verify before finishing. If a step can't run on your machine, for example without Xcode 26.2, say so instead of skipping silently:
  - `swift test -c release` at the repository root
  - `xcodebuild -project Examples/Scanner/Scanner.xcodeproj -scheme Scanner -configuration Debug -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build`
- Use the commit and pull request style in CONTRIBUTING.md. Commit or push only when asked.
- Don't commit or modify `Examples/Scanner/App/LingBotMapV1`, `Examples/Scanner/App/ReconstructionModels`, `Examples/Scanner/App/StreamingModels`, `ModelCache`, datasets, or build output. Large files stay out of git.
- The app is camera-only. LiDAR data may appear only as offline ground truth.
