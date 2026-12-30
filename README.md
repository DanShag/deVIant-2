# deVIant-2

**Never left the game.**

![deVIant-2 — never left the game](docs/branding/banner.png)

[![Release](https://img.shields.io/github/v/release/DanShag/deVIant-2?color=brightgreen)](https://github.com/DanShag/deVIant-2/releases) ![Base](https://img.shields.io/badge/base-VODKA%200.9.2-blue) ![Platform](https://img.shields.io/badge/platform-Windows%20x64-blue) ![API](https://img.shields.io/badge/graphics-Direct3D%2012-blue) ![Language](https://img.shields.io/badge/language-Rust-orange) ![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)

`deVIant-2` is an active continuation of [deVIant](https://github.com/DanShag/deVIant) built on **VODKA 0.9.2**. It lets you run the supported Xbox Series title on Windows GPUs that lack hardware Mesh Shaders and Ray Tracing — primarily **NVIDIA Pascal (GTX 10-series)** — without sacrificing console-grade visuals or stability.

See [GitHub Releases](https://github.com/DanShag/deVIant-2/releases) and [CHANGELOG.md](CHANGELOG.md) for the latest changes.

> [!IMPORTANT]
> **No game files included.** This repository and its releases contain **zero** original game executables, assets, saves, shader caches, or proprietary SDK binaries. Supply your own legally obtained copy of the supported Xbox Series title (build `1.0.2.1`). This project is independent and not affiliated with the title's developer, publisher, Microsoft, NVIDIA, or AMD.

---

## Why `deVIant-2`?

- **Console-grade visuals, no fake FPS shortcuts:** Full native Xbox Series S draw distance, LODs, shadows, volumetrics, `16×` anisotropic filtering, working car headlights/glass, and zero missing vehicle trim or world geometry.
- **Real indirect lighting:** Uses directional bounce lighting instead of a flat gray fill, with live presets you can switch in-game and soft-knee highlight clamping (`ambient-live.txt`).
- **Smooth frame pacing & lower latency on GTX 10:** Combines **AMD FSR 3.1.6** upscaling, a built-in Direct3D 12 frame generator (**MVFG 2×–4×**, no Tensor Cores needed), native vertex-shader lowering bypassing `meshemu` (`0` indirect `meshemu` fallbacks across 1.2B+ draws in a 5-hour playtest), Pascal-optimized foliage/cloud/shadow/GI compute shaders, `TitleHeap` residency priority + background VRAM trimming, and `tickhold` latency reduction (~50% lower `tick→card` latency).
- **Easy to configure:** Change graphics, sharpening, lighting presets, and controls live inside the game with **`F10`**, or tweak a few plain-text lines in `Run-Pascal.cmd`.

---

## Quick start

> [!WARNING]
> **Always use the pre-packaged release ZIP + `Install.cmd` + `Run-Pascal.cmd` on GTX 10.** Do **not** install `deVIant-2` by building bare `vodka.exe` from source through third-party launchers (e.g. America's Launcher) — a bare source build omits `d3d12.dll` (the `meshemu` fallback proxy), `meshemu\tools\meshemu-conv.exe`, `shader-replace\`, and `ambient-live.txt`, causing missing geometry on Pascal GPUs.

1. **Download and extract** the latest `deVIant-2-*-win64.zip` from [GitHub Releases](https://github.com/DanShag/deVIant-2/releases) into a **writable folder outside your title directory** (for example `D:\deVIant-2\`).
   - Make sure the drive holding your cache has **at least 15–20 GB free**.
   - **Do not** copy files from `pascal-gtx10` or stock `VODKA` over this folder — everything inside is matched to this build.
   - *(Optional)* Verify your download against `SHA256SUMS.txt` using `Get-FileHash -Algorithm SHA256 .\deVIant-2-*.zip`.
2. **Download required official runtimes (one step):**
   Because the release ZIP cannot redistribute third-party SDK DLLs, double-click **`Install.cmd`** once (or run the commands below in PowerShell) to download and verify Microsoft D3D12 Agility SDK, AMD FSR 3.1.6, and SDL3:
   ```powershell
   .\scripts\get-runtimes.ps1 -Components D3D12,FSR,SDL3
   .\scripts\check-install.ps1
   ```
   *(Optional: add `,XeSS` if you want to try Intel XeSS upscaling.)*
3. **First launch:**
   Drag your legally obtained Xbox Series title folder onto **`Run-Pascal.cmd`**, or run:
   ```cmd
   Run-Pascal.cmd "D:\Games\YourTitleFolder"
   ```
   To save the path permanently so double-clicking `Run-Pascal.cmd` works with no arguments:
   ```powershell
   .\scripts\import-game.ps1 "D:\Games\YourTitleFolder"
   ```
4. **Wait for one-time shader & mesh caching:**
   On the first launch, pipelines and mesh shaders are compiled and cached to disk (a progress bar appears at the top of the screen). This takes **5–15 minutes once** depending on your CPU. Do not close the window — every launch afterwards starts fast.
5. **Recommended in-game setting:**
   Open **Pause → Settings → Controls** inside the title and set the controller scheme to **`Classic`** for best mouse & keyboard feel.

---

## Controls & basic settings

### In-game hotkeys

- **`F10`** — open live settings menu (Graphics, Display, Controls, Key bindings, Lighting preset, Sharpening filter)
- **`F9`** — cycle performance overlay (compact / frame-time graph / off)
- **`F7`** — toggle First-Person camera (when enabled in `F10`)
- **`F6`** — lock/unlock mouse cursor · **`Alt+Enter`** — toggle borderless/fullscreen
- **`[` / `]`** — adjust mouse aim sensitivity live

### Common settings in `Run-Pascal.cmd`

Open `Run-Pascal.cmd` in Notepad to adjust the main options (no rebuild needed):

| Setting | Default | What it does |
| --- | --- | --- |
| `LARP_RESOLUTION` | `1920x1080` | Output resolution (`1920x1080`, `1600x900`, `1280x720`, etc.). |
| `LARP_UPSCALER_SCALE` | `0.7` | Internal render scale (`0.7` = `1344×752` at 1080p). Lower to **`0.6`** or **`0.65`** for +2–4 real FPS on GTX 1060/1070; raise to **`0.75`**–**`0.8`** for a sharper image on GTX 1070 Ti / 1080 / 1080 Ti. |
| `LARP_SHARPENING` | `0.25` | FSR sharpening strength (`0.0`–`1.0`). Higher values look crisper but can add shimmer on foliage and car wheels. |
| `LARP_FRAME_GENERATION` | `2x` | Frame generation multiplier (`off`, `2x`, `3x`, `4x`). Tip: if aiming feels heavy in gunfights below 16 real FPS, try `off`, or use `Run-Pascal-60Lock.cmd` (`20` cap × `3x`) for smooth cruising. |
| `LARP_DISPLAY_MODE` | `fullscreen` | `fullscreen` or `borderless`. |
| `LARP_DATA_DIR` / `LARP_CACHE_DIR` | *(local default)* | Uncomment in `Run-Pascal.cmd` to move saves (`data`) and shader caches (`cache`) to another drive with 15–20+ GB free. Keep `LARP_DATA_DIR` intact when clearing caches! |

<details>
<summary><strong>Advanced configuration (all <code>Run-Pascal.cmd</code> flags, <code>ambient-live.txt</code>, and settings to avoid)</strong></summary>

#### Additional `Run-Pascal.cmd` variables

| Variable | Default | Notes |
| --- | --- | --- |
| `LARP_UPSCALER` | `fsr` | `fsr` (AMD FSR 3.1.6, fastest and cleanest in motion on Pascal) or `xess` (needs `xess\libxess.dll`; slower and softer). Never use `dlss` on GTX 10. |
| `LARP_SECONDARY_MIP_BIAS` | `soft` | AMD FSR 3.1-spec `-0.515` MIP bias (replaces `-1.515` over-sharpening and enables the native vectorized road shader). |
| `LARP_NATIVE_CORNER_VS` | `1` | Lowers eligible mesh shaders directly to native 1-step `vs_6_6` Corner VS inside `larp-shader`, bypassing `meshemu` (`0` indirect `meshemu` draws in open-world/night scenes). Set `0` to fall back to `meshemu`. |
| `LARP_CORNER_VS_WAVE_FOLD` | `1` | Folds pure waterfall loops and uniform wave guards in `corner_vs.rs`, lowering 8 additional skipped mesh shaders (`-1.03 ms`, `-300+ MB` VRAM). |
| `LARP_PHASEA_ADCE` | `1` | Strips dead control dependencies and vertex-unpacking chains in Corner VS Phase A (`larp-shader`). |
| `LARP_DEPTH_ONLY_PRUNE` | `1` | Strips unused non-SV outputs from depth-only mesh/vertex pipelines (`1,024` pipelines pruned cleanly). |
| `LARP_CORNER_REPLACE` | `1` | Enables Pascal-tuned native `corner_vs` HLSL overrides for the top open-world foliage mesh shaders (`89a6`, `adc5`, `a6a6`). |
| `LARP_RESIDENCY_TITLE_HEAP` | `1` | Keeps `TitleHeap` at high residency priority on 8 GB GPUs to prevent WDDM VRAM evictions during long sessions. |
| `LARP_EXP_AMBIENT_CLEAN` | `1` | Skips small secondary/PIP viewports in the ambient pass. |
| `LARP_FRAME_GENERATOR` | `mvfg` | Built-in D3D12 compute frame generator. |
| `LARP_FG_TURN_RESET_RATE` | `400` | Resets MVFG when turning faster than `N` deg/sec (capped at `45°`/frame). |
| `LARP_SWAPCHAIN_BUFFERS` / `LARP_SWAPCHAIN_MAX_LATENCY` | `4` / `4` | Waitable swapchain configuration keeping MVFG presentation pacing smooth (`~0.17 ms`). |
| `LARP_REFLEX` | `boost` | Keep `boost` (and exclude `vodka.exe` in RTSS / MSI Afterburner). |
| `LARP_HEAP_SCATTER` | `0` | Keep `0` on Pascal (`1` regresses GPU frame time by `+1.4` to `+2.2 ms`). |
| `LARP_LOG_FILE` | `last-run.log` | Lightweight runtime log (1 summary line every 5 s + hitches). Attach this file to bug reports. |

#### Switches to AVOID on Pascal (tested and proven harmful)

- Do **not** enable `LARP_LAZY_PIPELINES=1` (causes heavy compile hitches while driving).
- Do **not** enable `LARP_ASYNC_MESH=1` (drops thousands of mesh draws, causing missing buildings and pop-in).
- Do **not** enable `LARP_HEAP_SCATTER=1`, `LARP_INLINE_GRAPHICS_BIND=1`, `LARP_COPY_SLAB_BUDGET=1`, or `LARP_CLAMP_HOIST=1` (tested on GP104 and proven neutral or slower).
- Do **not** set `LARP_LINK_MESH_PRUNE_THRESHOLD=4` (triggers >16,000 color-linked re-translations and >20 min cold startup; kept opt-in `0`).
- Do **not** set `LARP_MVFG_MAX_INFLIGHT=1` (causes alternating `17 ms / 85 ms` frame-pacing oscillation).
- Do **not** re-add legacy `LARP_SKIP_PIPELINES=...` unless bisecting (breaks car headlights, glass, and indirect lighting).

#### Live lighting (`ambient-live.txt`)

`ambient-live.txt` is polled every 0.5 seconds while the game runs — edit, save, and see changes immediately (or switch presets in **`F10 → Lighting preset`**). A backup of the neutral-fill profile is kept in `ambient-live-default.txt`.

```ini
ambient=6.0      # directional bounce GI strength (higher = brighter interiors/shadows)
neutral=0        # 0 = true directional bounce GI + AO (best visuals); 2 = flatter neutral fill
chroma=1         # scrubs chromatic artifacts on foliage edges
raymiss=1        # keeps sky reflection miss pass active
specular=1.0,0.0 # bounds leaked exterior daytime sky in indoor reflections (Role::Miss targeted UAV barrier)
replaced=0       # 0 = use native reflection path
self=0.85        # feedback damping (prevents red/pink color runaway indoors)
hue=1.6          # max per-channel saturation ratio vs luminance
calm=0.75        # temporal smoothing (prevents brightness pumping while moving)
knee=0.55        # soft highlight knee (reduces green tint and distant pop-in flashes)
evsoft=1         # soft exposure response
most=8           # upper clamp on leftover title lighting
night=0.18       # minimum ambient floor outdoors at night
preset_day=6,0.9
preset_night=1,0.01
scene=4.0        # caps night floor relative to slow scene luminance so nights stay natural
```

#### `settings.ini` and `bindings.ini`

- **`settings.ini`** (inside `LARP_DATA_DIR\7952987A\settings.ini`) — controlled live via **`F10`**. Keep Series S defaults (`default`) for LOD/culling/shadows if you want zero pop-in; lowering `small_cull_threshold` / `lod_scale` / `grass_lod` trades draw distance for ~1–2 FPS.
- **`bindings.ini`** (beside `vodka.exe`) — keyboard/mouse bindings and mouse sensitivity (`sensitivity = ...`). Reloads live on save, or edit via **`F10 → Controls`**.

</details>

---

## Expected performance

On a **GTX 1070 8 GB** at **1080p** (FSR `0.7`, full Xbox Series S graphics defaults, directional lighting, MVFG `2×`):

- **5-hour continuous live playtest (open world, city, interiors, cutscenes):** **~20.7 real FPS mean** (`50.7 ms`, **~41 FPS** displayed with MVFG 2×; peaks up to **49.5 real FPS**), `0` crashes, `0` errors, `0` WDDM VRAM evictions, and `1.2B+` native Corner VS draws (`0` indirect `meshemu` fallbacks).
- **Night reference scene (Station):** ~**22.4–22.7 real FPS** (`44.2–44.6 ms`, **45 FPS** displayed with MVFG 2×), 1% low **20.35–20.52 real FPS**, **`-274 MB` VRAM** (`5.60 GB` peak).
- **Daytime open-world walk (foliage / houses / pier):** **19.1–20.7 real FPS** (`48.4–52.2 ms`, **38–41 FPS** displayed with MVFG 2×), **`-1.33 ms`** raw / **`-304 MB` VRAM** (`6.19 GB` peak) vs `v0.4.0rc` P0 baseline.
- **Interiors:** **23–28 real FPS** (`35.8–44.4 ms`, **45–55+ FPS** displayed with MVFG 2×), with **`-29.7%`** faster checkerboard shadow masks (`5cf00dc3`) and faster final-gather GI (`2dc364df`).
- **Stronger Pascal GPUs** (GTX 1070 Ti / 1080 / 1080 Ti) scale above these numbers and can comfortably try `LARP_UPSCALER_SCALE=0.75` (`1440×816`) or `0.8`.
- **Need more FPS?** Lowering `LARP_UPSCALER_SCALE` to `0.6` (`1152×656`) or switching `ambient-live.txt` to `neutral=2` adds roughly **+3–6 real FPS**.

<details>
<summary><strong>Detailed GTX 1070 benchmarks &amp; test system</strong></summary>

#### Test system

| Component | Specification |
| --- | --- |
| **CPU** | AMD Ryzen 7 5700X (8C/16T) |
| **GPU** | ASUS ROG Strix GeForce GTX 1070 OC 8 GB (GP104 Pascal, `sm_61`, P0 `1949–1961 MHz` SM / `4551–4568 MHz` VRAM, 160–170 W PL) |
| **RAM** | 32 GB DDR4-3600 (31 GiB usable) |
| **OS / Driver** | Windows 11 x64 `26300`, NVIDIA Driver `582.78`, DirectX Agility SDK `1.620.2` |
| **Profile & settings** | Xbox Series S (`--console series-s`), `1920×1080`, **FSR 3.1.6 `0.7` (`1344×752`)**, `soft` MIP bias + `RCAS 0.25`, **16× AF ON**, full native Series S LOD/cull/shadows/volumetrics/SSRO, `neutral=0` directional GI + `specular=1.0,0.0`, **MVFG 2×**, `LARP_NATIVE_CORNER_VS=1`, `LARP_CORNER_VS_WAVE_FOLD=1`, `LARP_PHASEA_ADCE=1`, `LARP_DEPTH_ONLY_PRUNE=1`, `LARP_CORNER_REPLACE=1`, `LARP_RESIDENCY_TITLE_HEAP=1`, RTSS off |

#### Measured GTX 1070 8 GB results (`v0.4.5`, Clean `LARP_CARD_TIMES=0`, warm cache)

| Scenario | Real FPS (frame time) | Displayed FPS (MVFG 2×) | Notes |
| --- | --- | --- | --- |
| **Daytime open-world walk** (end-to-end ABBA vs `ea3ffd7`) | **`19.14 FPS`** (`52.24 ms`; Houses `48.38`, Pier `51.53`, Leaves `57.71`) | **`38–41 FPS`** | **`-1.33 ms` raw (`-0.91 ms` FE OLS, `-1.06 ms` matched draws)**, `p99 -0.98 ms`, **`-304 MB` VRAM** (`6190 MB`, `+360 MB` room), `meshemu_corner_indirect: 327,680 → 0` |
| **Night Station reference** (end-to-end ABBA vs `ea3ffd7`) | **`22.43 FPS`** (`44.58 ms`; `44.16 ms` Wave 4 ABBA) | **`45 FPS`** | **`-0.33 ms` raw (`-0.60 ms` OLS)**, `p99 -0.34 ms`, **`-274 MB` VRAM** (`5600 MB`, `+220 MB` room), `meshemu_corner_indirect: 131,072 → 0`, `MAE 1.86/255` |
| **5-hour live playtest** (`235.6 min` gameplay, `2,827` windows) | **`20.71 FPS` mean** (`50.69 ms`, med `19.50 FPS`, max `49.5 FPS`) | **`~41 FPS` avg** | **`1,202,617,806` native Corner VS draws (`0` indirect `meshemu`)**, `0` errors, `0` crashes, `0` `DEVICE_HUNG`, `0` VRAM evictions (peak `7161 MB`), `usable=166 refused=0` |
| **Interiors** (Wave 4 profiler on house interior) | **`23–28 FPS`** (Clean) | **`45–55+ FPS`** | `5cf00dc3` **`-29.7%`** (`1.814 → 1.276 ms`), `2dc364df` **`-5.5%`** (`0.938 → 0.886 ms`), `f133e35e` dropped below top-N, `1% low +0.53 FPS` |
| **Optional `FSR 0.75` (`1440×816`)** | **`~20 FPS`** (`~49.5–50.5 ms`) | **`40 FPS`** | Costs `~+2.5 ms` over `0.70`; recommended on GTX 1070 Ti / 1080 / 1080 Ti |

</details>

<details>
<summary><strong>Visual &amp; architectural comparison: <code>deVIant-2</code> vs older <code>PascalVODKA</code></strong></summary>

| Area | Older `PascalVODKA` (`0.7.5` defaults / tuned presets) | **`deVIant-2` (`VODKA 0.9.2` base)** |
| --- | --- | --- |
| **Mesh geometry & pipeline path** | `158–462` mesh pipelines dropped (`root signature too large`) — missing car trim, rocker panels, badges, and world props | **`0` dropped mesh pipelines** + **Native Direct-to-Corner-VS (`LARP_NATIVE_CORNER_VS=1` + `LARP_PHASEA_ADCE=1` + `LARP_CORNER_REPLACE=1`)** bypassing `meshemu` for almost every mesh shader (only ~23 fallback meshes left; **`-96.6%`** indirect `meshemu` draws, full 64-DW root sigs) |
| **Indirect lighting & interiors** | Flat neutral fill (`neutral=2`) — washed-out / uniform shadows and flatter interiors | **True directional bounce GI + AO (`neutral=0`)** with **`0%` `radiance` failures**, soft highlight knee (`knee=0.55`, `evsoft=1`, `self=0.85`, `calm=0.75`, `scene=4.0`), and startup prewarm |
| **Night headlights, taillights & glass** | Shipped `LARP_SKIP_PIPELINES=...` workaround — could produce white/broken car headlights, glass, or missing indirect bounces | **No `LARP_SKIP_PIPELINES`** — clean night headlights, vehicle glass, and local-light shadows (`LARP_DROP_UNBUILT_RT=1` safely drops only unbuilt BVH walks) |
| **World LOD, culling, shadows & volumetrics** | Tuned presets cut `small_cull_threshold`, `lod_scale`, `grass_lod`, `ssro`, shadows, and volumetrics (~800–900 fewer draws, visible pop-in while driving) | **Full native Xbox Series S defaults** (`16× AF ON`, full LOD/cull/shadows/volumetrics/SSRO) |
| **Upscaling & foliage** | Native or lower scale; over-sharpened MIP bias / older foliage paths | **AMD FSR 3.1.6 at `0.7` (`1344×752`)**, AMD-spec `soft` (`-0.515`) MIP bias + **`RCAS 0.25`** (clean foliage/wheels/signs, native vectorized road shader `d4f7`) + **4 restored foliage pairs** |

</details>

---

## Requirements & GPU compatibility

- **OS:** Windows 10 (1909+) or Windows 11 x64
- **CPU:** Any 64-bit CPU with **AVX2** (Intel Haswell / AMD Excavator or newer)
- **RAM & Storage:** **16 GB+ RAM** (32 GB recommended), **15–20 GB free disk space** for shader & mesh caches
- **VRAM:** **8 GB+ recommended** (long sessions peak around `6.5 GB`)
- **Direct3D 12:** Feature Level `12_1`, Shader Model `6.6+`, Resource Binding Tier 3, Enhanced Barriers (provided via Agility SDK), and Wave Ops

| GPU Family | Status | Notes |
| --- | --- | --- |
| **NVIDIA Pascal 8–11 GB** (GTX 1070, 1070 Ti, 1080, 1080 Ti, Titan X/Xp) | **Supported (primary target)** | Verified on GTX 1070 8 GB OC. Stronger cards (1070 Ti / 1080 / 1080 Ti) will run faster. |
| **NVIDIA Pascal 6 GB** (GTX 1060 6 GB) | **Likely boots, tight VRAM (untested)** | Lower `LARP_UPSCALER_SCALE` to `0.5–0.6` and enable `LARP_COPY_SLAB_BUDGET=1` + `LARP_COPY_SLAB_BINS=1`. |
| **NVIDIA Pascal 3–4 GB** (GTX 1050, 1050 Ti, 1060 3 GB) | **Not recommended** | Not enough VRAM — the world and mesh cache easily exceed 5.5–6.5 GB. |
| **NVIDIA Volta** (TITAN V 12 GB) | **Very likely works (untested)** | Supports all required D3D12 features; upstream `meshemu` was originally developed on TITAN V. |
| **NVIDIA Turing GTX 16** (GTX 1650–1660 Ti) | **Likely works with one tweak (untested)** | GTX 16 has **hardware Mesh Shaders** (no DXR). **Remove or rename `d3d12.dll`** beside `vodka.exe` so meshes run natively, while keeping `ambient-live.txt` and `LARP_DROP_UNBUILT_RT=1`. Watch the 4–6 GB VRAM limit. |
| **NVIDIA Maxwell** (GTX 960–980 Ti, Titan X Maxwell) | **Not supported** | Capped at Resource Binding Tier 2; `deVIant-2` requires Tier 3 + SM 6.6. |
| **AMD Polaris / Vega / RDNA 1** (RX 470–590, Vega, RX 5500–5700 XT) | **Untested (high risk)** | Not validated on AMD drivers; AMD's DXIL compiler frequently rejects translated shaders under `meshemu`. |
| **NVIDIA RTX 20/30/40/50, AMD RX 6000+, Intel Arc** | **Use upstream VODKA instead** | These GPUs have native Mesh Shaders (and DXR on RTX / RDNA 2+). Running `meshemu` adds unnecessary overhead — use [upstream VODKA](https://github.com/skuza-oss/vodka). |

---

## Troubleshooting & known issues

- **Indoor fog/smoke, bright floating dust motes & localized overexposure (Known issue in `v0.4.5`):** Outdoor visuals are clean, but inside certain dark or mixed-lighting interiors under `LARP_RT_MISS=1`, dense glowing haze/smoke, bright white floating dust particles, localized surface overexposure (bright windows/beds), and unnatural lighting can appear. This stems from unoccluded volumetric fog scattering (no `air=` fog cap active by default) and dropped ray-traced sun-leak plug passes (`CS_RTDistantShadowTraceLeakPlug*`). Tracked for the next release.
- **Rare square lighting/shadow cutoffs (Known issue in `v0.4.5`):** Under certain light sources, lighting or shadows can occasionally clip along a sharp rectangular tile boundary. Tracked for investigation and bisection.
- **In-game phone screen brightness inconsistency (Known issue in `v0.4.5`):** The phone screen can appear noticeably dark in bright interiors (e.g. brightly lit offices/banks where scene luminance falls into the mid-range dead zone of the current emissive curve) while still appearing slightly bright outdoors at noon. Tracked for the next release.
- **Stuttery frame pacing with MSI Afterburner / RTSS running:** Exclude `vodka.exe` in RTSS. External latency markers interfere with NVIDIA Reflex pacing.
- **FPS dips in heavy gunfights / dense intersections:** On a GTX 1070 8 GB, peak combat scenes can still dip toward `~15` real FPS. Lowering `LARP_UPSCALER_SCALE` to `0.6`–`0.65` helps; disabling MVFG (`LARP_FRAME_GENERATION=off`) gives raw mouse input if aiming feels heavy.
- **Brief one-time hitch in brand-new areas:** Visiting an unseen area may compile a new graphics pipeline once, then save it to disk so future launches pre-warm it automatically.
- **Upgrading from `v0.4.0rc` or `v0.3.0`:** Always extract `v0.4.5` into a fresh folder and run `Install.cmd` rather than overwriting older files (keep your `data\` folder for saves/settings). Expect a one-time shader/PSO warmup (~8–15 min) on first launch.

---

<details>
<summary><strong>Build from source (for developers)</strong></summary>

### Prerequisites

- Windows 10/11 x64
- Rust toolchain (`rustup`, Rust **1.88+**, MSVC `x86_64-pc-windows-msvc` target)
- Visual Studio 2022 Build Tools (Desktop development with C++) & Windows SDK

### Compile

```powershell
# Optional: keep ~15 GB Cargo build artifacts on a drive with plenty of free space
$env:CARGO_TARGET_DIR = 'D:\deVIant2-build'

# Build release runtime binary
cargo build --release --locked --bin vodka

# Run targeted tests (no title files required)
cargo test --locked -p larp-gpu --lib pipeline::manifest::tests
cargo test --locked -p larp-gpu --lib shader_replace::tests
cargo test --locked -p larp-shader
```

The compiled executable is written to `<CARGO_TARGET_DIR>\release\vodka.exe`. Stage it alongside `d3d12.dll`, `meshemu\`, `shader-replace\`, `ambient-live.txt`, `bindings.ini`, `Run-Pascal.cmd`, and `scripts\`, then fetch `D3D12`, `FSR`, and `SDL3` via `scripts\get-runtimes.ps1`.

</details>

---

## Credits & attribution

`deVIant-2` stands on the shoulders of the open-source `VIctory` / `larp` / `VODKA` / Pascal community:

- **[skuza / VODKA](https://github.com/skuza-oss/vodka)** (`v0.9.2`) — core Windows x64 runtime, CPU/GPU pipeline optimizations, `larp-shader` translator, FSR 3.1/XeSS/MVFG integration, and `F10` live settings UI.
- **[ClemEsBot1 / vodka-continued](https://git.gtahub.st/ClemEsBot1/vodka-continued)** (and upstream contributors incl. `@rison1337` VODKA `#1566`) — selective Tier-1 memory/residency/stability ports (`LARP_RESIDENCY_TITLE_HEAP`, `poolheap` retirement fix, FSR/MVFG/staging/TextureReuse trims, crash guards, 256-stripe `FirstBind`, generalized 41-shader road normal gradients).
- **[recompdev / Tequila](https://github.com/recompdev/tequila)** (`2dc2158`) — GP104 compiler passes (`FLM3`, bounded loops, 32-thread compute widening, LDS preload), VRAM trim, OOM give-back, `copyslab`/`cardawake`/`depthmem`/`tickhold`/`bubbles`, `crashguard`, NaN input sanitizer, and SM 6.6 shader replacements.
- **CheatoOfficial / PascalVODKA** — original VODKA + GTX 10 integration, launcher workflows, `ambient-live.txt` presets, and Pascal tuning.
- **[cicicitroen / pascal-gtx10](https://github.com/cicicitroen/pascal-gtx10)** — GTX 10 mesh-proxy integration, `LARP_RT_MISS` local-shadow miss forms, ambient stand-in, and Pascal fixes.
- **JamieTheAnything (`meshemu` / FF7R Mesh-Shaderless patch)** — `d3d12.dll` mesh-shader emulation proxy, `meshemu-conv`, and 1-step `Corner VS` conversion.
- **[larpcity / larp](https://github.com/larpcity/larp)** & **[Marvisak / VIctory](https://github.com/Marvisak/VIctory)** — foundational Xbox Series compatibility layer, loader, HLE runtime, and GFX10-to-DXIL recompiler.
- **Community contributors & sibling forks:** `ps5-mvfg`, `Belobug / VIctory-Belobug-AMD`, `nerofrizzy / Whiskey`, `outcome / VI-Ultrawide`, `avatarmanz / VIctory-7900XTX`, `DexNom`, `Darner`, `CNF`, and all testers of [DanShag/deVIant](https://github.com/DanShag/deVIant).

---

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE). Third-party runtime components (`D3D12` Agility SDK, AMD FidelityFX FSR, `meshemu`, DXC, SDL3) retain their respective upstream licenses.