## What changed

Describe the bug, regression, or improvement and why this change is needed. Link any related issue and credit upstream/donor commits if ported.

## Verification

- **Build & tests:** Exact `cargo build` / `cargo test` commands and results.
- **Hardware run (if applicable):** GPU + VRAM, driver version, scene, settings (`FSR` scale, `MVFG`), before/after clean frame time (`LARP_CARD_TIMES=0`), and visual check (roads, foliage, headlights/glass, shadows).
- **Untested / limitations:** State anything that was not verified on real hardware.

## Checklist

- [ ] No game assets, saves, shader caches, proprietary SDK DLLs, or personal paths/logs included.
- [ ] Preserves visual quality (no regressions or hidden quality downgrades).
- [ ] New runtime-only `LARP_*` switches registered in `manifest.rs` (`RUNTIME_ONLY`).
- [ ] License headers and upstream/donor attributions preserved (GPL-3.0-or-later).
