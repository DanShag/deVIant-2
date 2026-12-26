# Contributing to deVIant-2

Contributions that improve stability, visual fidelity, or frame pacing on pre-mesh / non-RT GPUs are welcome. The most useful contribution is a reproducible bug report, hardware telemetry on an untested GPU, or a focused, verifiable patch.

## Project scope & priorities

- **Target hardware:** NVIDIA Pascal (`GTX 10` series, primary reference: GTX 1070 8 GB OC) and other Direct3D 12 GPUs without hardware Mesh Shaders or DXR (Volta, Turing GTX 16, AMD Polaris / Vega / RDNA 1 — see `README.md` for current compatibility notes).
- **Visual quality first:** Do not trade away visual integrity (dropped meshes, black roads, broken headlights/glass, stripped shadows/volumetrics, disabled 16× AF, or `neutral > 0` flat lighting) for synthetic FPS numbers.
- **No game assets or personal data:** Never commit or attach proprietary game files, extracted shaders, save files, shader caches, third-party SDK DLLs, or unredacted logs/dumps containing personal usernames or local paths.
- **License & attribution:** This repository is licensed under **GPL-3.0-or-later**. Preserve upstream copyright headers, license notices, and donor attributions when adapting work from upstream `VODKA`, `PascalVODKA`, `meshemu`, or sibling forks.

## Reporting issues

Before opening an issue, check existing issues and `README.md` (especially *Known Issues* and *Hardware Compatibility*). Include:

- `deVIant-2` release tag or commit hash (`vodka.exe --version`).
- Exact GPU + VRAM, GPU driver version, CPU, RAM, and Windows version.
- Resolution, upscaler (`FSR` scale / sharpening), frame generation mode (`MVFG 2x/3x/off`), and any changes to `Run-Pascal.cmd` or `ambient-live.txt`.
- Redacted `last-run.log` and `meshemu\meshemu.log` from the same run (remove usernames and personal paths first).

## Pull requests

- Keep each PR focused on one clear fix or improvement.
- State exact build and test commands run (e.g. `cargo test --locked -p larp-gpu --lib ...`, `cargo build --release --locked --bin vodka`), plus what could **not** be verified on real hardware.
- For performance or shader changes: include GPU, driver, scene, warm-cache clean measurements (`LARP_CARD_TIMES=0`), before/after frame times, and visual verification confirming zero regressions (asphalt, headlights/glass, foliage, shadows, night/indoor lighting).
- Any new runtime-only `LARP_*` switch must be registered in `RUNTIME_ONLY` (`crates/larp-gpu/src/pipeline/manifest.rs`) so shader caches are not unnecessarily invalidated.
- If you used AI assistance, note it honestly in the PR description alongside what you manually verified.
