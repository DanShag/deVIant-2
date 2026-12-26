# deVIant-2

**Never left the game.**

![deVIant-2 — never left the game](docs/branding/banner.png)

An active continuation of [deVIant](https://github.com/DanShag/deVIant), porting the **NVIDIA Pascal (GTX 10)** non-mesh / non-RT graphics stack (`PascalVODKA` / `pascal-gtx10` / `meshemu`) onto a modern **VODKA 0.9.2** (`larp`) foundation — targeting both **console-grade image quality** and real performance on GPUs without hardware Mesh Shaders or DXR.

![Version](https://img.shields.io/badge/release-v0.3.0-brightgreen) ![Base](https://img.shields.io/badge/base-VODKA%200.9.2-blue) ![Platform](https://img.shields.io/badge/platform-Windows%20x64-blue) ![API](https://img.shields.io/badge/graphics-Direct3D%2012-blue) ![Language](https://img.shields.io/badge/language-Rust-orange) ![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)

> [!IMPORTANT]
> **No game files included.** This repository and its releases contain **zero** original game executables, assets, saves, shader caches, or proprietary SDK binaries. Supply your own legally obtained copy of the supported Xbox Series title (build `1.0.2.1`). This project is independent and not affiliated with the title's developer, publisher, Microsoft, NVIDIA, or AMD.

---

## Visual quality first (why `deVIant-2` vs `PascalVODKA`)

Raw FPS numbers are easy to inflate if you strip away geometry, lighting, and draw distance. **`deVIant-2` deliberately refuses to fake performance by downgrading the image** — visual fidelity is already noticeably ahead of older `PascalVODKA` builds, and all performance work is built on top of that baseline:

| Area | Older `PascalVODKA` (`0.7.5` defaults / tuned presets) | **`deVIant-2 v0.3.0` (`VODKA 0.9.2` base)** |
| --- | --- | --- |
| **Mesh geometry & pipeline path** | `158–462` mesh pipelines dropped (`root signature too large`) — missing car trim, rocker panels, badges, and world props | **`0` dropped mesh pipelines** + **Native Direct-to-Corner-VS (`LARP_NATIVE_CORNER_VS=1`)** bypassing `meshemu` for `>16,384` `VS+PS` PSOs (`99.1%` fewer direct `meshemu` draws, full 64-DW root sigs) |
| **Indirect lighting & interiors** | Flat neutral fill (`neutral=2`) — washed-out / uniform shadows and flatter interiors | **True directional bounce GI + AO (`neutral=0`)** with **`0%` `radiance` failures** (`self=0.95`, `calm=0.88`, `chroma=1`, `scene=6`) and startup prewarm |
| **Night headlights, taillights & glass** | Shipped `LARP_SKIP_PIPELINES=...` workaround — could produce white/broken car headlights, glass, or missing indirect bounces | **No `LARP_SKIP_PIPELINES`** — clean night headlights, vehicle glass, and local-light shadows (`LARP_DROP_UNBUILT_RT=1` safely drops only unbuilt BVH walks) |
| **World LOD, culling, shadows & volumetrics** | Tuned presets cut `small_cull_threshold`, `lod_scale`, `grass_lod`, `ssro`, shadows, and volumetrics (~800–900 fewer draws, visible pop-in while driving) | **Full native Xbox Series S defaults** (`16× AF ON`, full LOD/cull/shadows/volumetrics/SSRO) |
| **Upscaling & foliage** | Native or lower scale; over-sharpened MIP bias / older foliage paths | **AMD FSR 3.1.6 at `0.7` (`1344×752`)**, AMD-spec `soft` (`-0.515`) MIP bias + **`RCAS 0.25`** (clean foliage/wheels/signs, native vectorized road shader `d4f7`) + **4 restored foliage pairs** |

> **Need more FPS on a weaker GPU?** You can still trade visuals for +3–6 real FPS in one line of `Run-Pascal.cmd` (e.g. `LARP_UPSCALER_SCALE=0.6`) or `ambient-live.txt` (`neutral=2`). On stronger Pascal GPUs (GTX 1080 / 1080 Ti), try `LARP_UPSCALER_SCALE=0.75` (`1440×816`) or `0.8`.

---

## What's new in `v0.3.0`

- **Native 1-step Direct-to-Corner-VS in `larp-shader` (`LARP_NATIVE_CORNER_VS=1`):** Lowers eligible GFX10 `ms_6_6` mesh shaders directly to `vs_6_6` Corner Vertex Shaders inside SSA IR (Phase A primitive/index slice → early `NaN` cull exit → Phase B live-only vertex shading with prefix-sharing, dead diamond-PHI arm pruning, `storePrimitiveOutput → nointerpolation` outputs, and loop-aware `OptProfile::Auto`), compiling plain native `VS+PS` Graphics PSOs with full 64-DW root signatures and bypassing `meshemu` (`>16,384` native PSOs, **−99.1%** direct `meshemu` draws, **−3.04 ms** pure GPU in profiler).
- **Loop-aware Pascal GP104 pixel `OptProfile::Auto`:** Uses `AggressiveSinkRematWide` on loop-free high-pressure pixel shaders and `BalancedRematWide` on loop-bearing pixel shaders (`−0.78 ms` Clean, zero compute regressions).
- **Waitable swapchain pacing & combat tuning:** `LARP_SWAPCHAIN_BUFFERS=4` + `LARP_SWAPCHAIN_MAX_LATENCY=4` + `TURN_RESET_RATE_CAP_DEG = 45°` (`LARP_FG_TURN_RESET_RATE=400`) cut `pacer_present_ms` by **`~65×`** (`11.46 ms → 0.17–0.18 ms`, `fg_present >= 15 ms = 0`).
- **8 GB VRAM MVFG reserve fix (`cardmem.rs`):** Built-in MVFG reserves a modest `64 MiB` instead of external-SDK FG headroom, reclaiming **`+1.6 GB`** of copy pool capacity (`FgReserve = 0`, `no_room = 0`, `level = 0`, `+710 MB` headroom in 100%-traffic stress runs).
- **Zero >120 ms startup/retrim freezes:** `ambient::prewarm()` runs during startup alongside `mvfg::prewarm` (removing the `522 ms` first-frame stall), and `drivercache.rs` skips heavy `long_wait` `VirtualUnlock` retrims while `> 4 GiB` system RAM is free (removing `151 ms` retrim hitches).
- **Cleaner FSR `0.7` picture (`soft` MIP bias + `RCAS 0.25`):** Replaces `-1.515` over-sharpening and `RCAS 0.5` with AMD FSR-spec `-0.515` (`LARP_SECONDARY_MIP_BIAS=soft`, which also unlocks the native vectorized road shader `d4f7cbbbf181e452`) and `LARP_SHARPENING=0.25`.

---

## Performance (`v0.3.0`)

### Test system

| Component | Specification |
| --- | --- |
| **CPU** | AMD Ryzen 7 5700X (8C/16T) |
| **GPU** | ASUS ROG Strix GeForce GTX 1070 OC 8 GB (GP104 Pascal, `sm_61`, P0 `1949–1961 MHz` SM / `4568 MHz` VRAM, 160–170 W PL) |
| **RAM** | 32 GB DDR4-3600 (31 GiB usable) |
| **OS / Driver** | Windows 11 x64 `26300`, NVIDIA Driver `582.78`, DirectX Agility SDK `1.620.2` |
| **Profile & settings** | Xbox Series S (`--console series-s`), `1920×1080`, **FSR 3.1.6 `0.7` (`1344×752`)**, `soft` MIP bias + `RCAS 0.25`, **16× AF ON**, full native Series S LOD/cull/shadows/volumetrics/SSRO, `neutral=0` directional GI, **MVFG 2×**, `LARP_NATIVE_CORNER_VS=1`, RTSS off |

### Measured GTX 1070 8 GB benchmarks (`v0.3.0`, Clean `LARP_CARD_TIMES=0`, warm cache)

| Scenario | Draws / frame | Real FPS (frame time) | Displayed FPS (MVFG 2×) | Notes |
| --- | ---: | --- | --- | --- |
| **Reference city scene** (Contour A, `traffic=0%`, settled `B1/B2`) | `4,919–5,068` | **`21.24 FPS`** (`47.04 ms` raw / `47.08 ms` norm; up to `21.5 FPS`) | **`42–43 FPS`** | **`p99 = 49.5–49.7 ms` (`20.1–20.2` real 1% low)**, `pacer = 0.18 ms`, `122.7 W` (peak `137.6 W`), `0` hitches/errors |
| **Dense city traffic stress** (Contour B, `traffic=100%`, `28` windows / `2,894` frames) | `5,549–6,271` | **`20.09–20.16 FPS`** (`49.78 ms` raw / `49.60 ms` norm, med `49.45 ms`) | **`40–41 FPS`** | `p99 = 53.16 ms` (`18.8` real 1% low), `pacer = 0.17 ms` (p90 `0.18`), **`copies_room = +710 MB`, `FgReserve = 0`, `no_room = 0`, `freezes > 120 ms = 0`** |
| **Optional `FSR 0.75` (`1440×816`)** (Contour A probe) | `4,915–4,957` | **`19.8–20.2 FPS`** (`~49.5–50.5 ms`) | **`40 FPS`** | Costs `~+2.5 ms` over `0.70`; recommended on GTX 1070 Ti / 1080 / 1080 Ti |

> Compared to `v0.2.1` (`18.6–19.0` real FPS / `52.5–53.7 ms`, `pacer 11.5 ms`), `deVIant-2 v0.3.0` delivers **`+2.2–2.5` extra real FPS (`−3.1 to −6.5 ms`)**, pushes even 1% low above `20` real FPS on the reference scene, cuts `pacer_present_ms` by **`~65×`**, eliminates MVFG `FgReserve` VRAM spills, and removes FSR over-sharpening artifacts.

---

## Hardware requirements & GPU compatibility

### Hard runtime requirements (verified in `host.rs` & `meshemu`)

- **OS:** Windows 10 (1909+) or Windows 11 x64.
- **CPU:** x86-64-v3 CPU with **AVX2** (Intel Haswell / AMD Excavator or newer). *Note: legacy AVX1-only builds (`vodka-avx1.exe`) are not included in `v0.3.0`.*
- **D3D12 capabilities:** Feature Level **12_1** (required by `meshemu`), **Shader Model 6.6+**, **Resource Binding Tier 3** (for SM 6.6 direct descriptor heap indexing), **Enhanced Barriers** (`D3D12_OPTIONS12`, provided via Agility SDK `1.620.2` in `D3D12\`), and wave operations.
- **RAM & Storage:** **16 GB+ RAM** (32 GB recommended), **15–20 GB free disk space** on the drive holding `LARP_CACHE_DIR` for compiled pipelines and `meshemu` shader cache.
- **VRAM:** **8 GB+ recommended.** Long open-world sessions peak around `6.5 GB` local VRAM.

### GPU compatibility matrix

| GPU Family | Expected Status | Technical Notes |
| --- | --- | --- |
| **NVIDIA Pascal 8–11 GB** (GTX 1070, 1070 Ti, 1080, 1080 Ti, Titan X/Xp) | **Primary target — works** | **Verified on GTX 1070 8 GB OC** (driver `582.78`). FL 12_1, SM 6.8, Tier 3, no Mesh Shaders (emulated via `meshemu`), no DXR (handled via `ambient` + `LARP_RT_MISS`), no native FP16 (lowered to FP32). GTX 1070 Ti / 1080 / 1080 Ti should scale noticeably above GTX 1070 numbers. |
| **NVIDIA Pascal 6 GB** (GTX 1060 6 GB) | **Likely boots — VRAM tight (untested)** | Same Pascal D3D12 feature set, so it should boot and render, but 6 GB VRAM will hit streaming pressure quickly. Lower `LARP_UPSCALER_SCALE` to `0.5–0.6` and enable `LARP_COPY_SLAB_BUDGET=1` + `LARP_COPY_SLAB_BINS=1`. |
| **NVIDIA Pascal 3–4 GB** (GTX 1050, 1050 Ti, 1060 3 GB) | **Not recommended / unlikely playable** | Insufficient VRAM (`meshemu` + world textures easily exceed 5.5–6.5 GB). |
| **NVIDIA Volta** (TITAN V 12 GB) | **Very likely works (untested here)** | FL 12_1, SM 6.6+, Tier 3, native FP16, no Mesh Shaders/DXR; upstream `meshemu` was originally developed on TITAN V. Not directly verified on `deVIant-2`. |
| **NVIDIA Turing GTX 16** (GTX 1650, 1660, 1660 Super, 1660 Ti) | **Likely works with caveat (untested)** | GTX 16 cards **have hardware Mesh Shaders** (no DXR). **Remove or rename `d3d12.dll`** beside `vodka.exe` so mesh draws run natively on hardware instead of being emulated, while keeping `ambient-live.txt` and `LARP_DROP_UNBUILT_RT=1`. Mind the 4–6 GB VRAM limit. |
| **NVIDIA Maxwell** (GTX 960, 970, 980, 980 Ti, Titan X Maxwell) | **Unlikely / probably will NOT work** | Maxwell 2.0 (GM20x) is capped at **Resource Binding Tier 2**, while `larp-shader` and `meshemu` require **SM 6.6 + Resource Binding Tier 3** (`ResourceDescriptorHeap`). |
| **AMD Polaris / Vega / RDNA 1** (RX 470–590, Vega 56/64, RX 5500–5700 XT) | **Unknown / untested (high risk)** | Hardware exposes FL 12_0–12_1 and Tier 3, and `larp-shader` inherits AMD paths, **but `VODKA 0.9.2 + meshemu` has not been validated on AMD drivers** and frequently fails in AMD's DXIL compiler. |
| **NVIDIA RTX 20/30/40/50, AMD RDNA 2/3/4 (RX 6000+), Intel Arc** | **Use upstream VODKA instead** | These GPUs have **native Mesh Shaders** (and DXR on RTX / RDNA 2+). Running `meshemu`'s `d3d12.dll` proxy on them adds large unnecessary overhead — use [upstream VODKA](https://github.com/skuza-oss/vodka) directly. |

---

## Quick start (how to run `v0.3.0`)

> [!WARNING]
> **Always use the pre-packaged release ZIP + `Install.cmd` + `Run-Pascal.cmd` on GTX 10.** Do **not** install `deVIant-2` by building bare `vodka.exe` from source through third-party launchers (e.g. America's Launcher) — a source build omits `d3d12.dll` (`meshemu` fallback proxy), `meshemu\tools\meshemu-conv.exe`, `shader-replace\`, and `ambient-live.txt`, which causes missing mesh geometry on Pascal GPUs.

1. **Download and extract** `deVIant-2-v0.3.0-win64.zip` from [GitHub Releases](https://github.com/DanShag/deVIant-2/releases) to a **writable folder outside your title directory** (for example `D:\deVIant-2\`), and verify its hash against `SHA256SUMS.txt`:
   ```powershell
   Get-FileHash -Algorithm SHA256 .\deVIant-2-v0.3.0-win64.zip
   ```
   - Ensure the drive holding your cache has **at least 15–20 GB free**.
   - **Do NOT** copy files from `pascal-gtx10` or stock `VODKA` over this folder — `d3d12.dll`, `meshemu\`, and `shader-replace\` are already matched to this build.
2. **Fetch required official runtimes (one command, SHA-256 verified):**
   Because the release ZIP does not redistribute third-party proprietary SDK DLLs, run **`Install.cmd`** (or PowerShell directly) once to download Microsoft D3D12 Agility SDK `1.620.2`, AMD FidelityFX FSR `3.1.6`, and `SDL3`:
   ```powershell
   .\scripts\get-runtimes.ps1 -Components D3D12,FSR,SDL3
   .\scripts\check-install.ps1
   ```
   *(Optional: add `,XeSS` if you want to try Intel XeSS upscaling.)*
3. **First launch:**
   Pass the folder containing your legally obtained Xbox Series `<title_executable>.exe` once:
   ```cmd
   Run-Pascal.cmd "D:\Games\YourTitleFolder"
   ```
   Or drag your title folder onto `Run-Pascal.cmd`. To save the path permanently so double-clicking `Run-Pascal.cmd` works with no arguments, run:
   ```powershell
   .\scripts\import-game.ps1 "D:\Games\YourTitleFolder"
   ```
4. **Wait for one-time shader & mesh precaching:**
   - On the first start, `vodka.exe` compiles host pipelines and `meshemu-conv.exe` converts mesh shaders into `meshemu\cache\` (a progress counter appears at the top of the screen).
   - This takes roughly **5–15 minutes once** depending on your CPU. Do not close the window while compiling — every launch afterwards starts fast.
5. **In-game hotkeys:**
   - **`F9`** — cycle performance overlay (compact / full frame-time graph / off)
   - **`F10`** — live settings menu (Graphics, Display, Controls, Key bindings, Lighting preset, Sharpening filter)
   - **`F7`** — toggle First-Person camera (when enabled in `F10`)
   - **`F6`** — lock/unlock mouse cursor · **`Alt+Enter`** — toggle borderless/fullscreen
   - **`[` / `]`** — adjust mouse aim sensitivity live

---

## How to configure & edit settings

Everything in `deVIant-2` is editable via plain text files beside `vodka.exe` — no rebuild required.

### 1. Editing `Run-Pascal.cmd` (launch profile, resolution, upscaler, MVFG, cache paths)

Open `Run-Pascal.cmd` in any text editor (Notepad / VS Code). Every `set` variable can be edited directly or overridden from your shell:

| Variable | Default (`v0.3.0`) | What it controls & safe tuning tips |
| --- | --- | --- |
| `LARP_RESOLUTION` | `1920x1080` | Output resolution (e.g. `1920x1080`, `1600x900`, `1280x720`). |
| `LARP_UPSCALER` | `fsr` | `fsr` (AMD FSR 3.1.6, fastest and cleanest in motion on Pascal) or `xess` (needs `xess\libxess.dll`; slower and softer in motion). Never set `dlss` on GTX 10. |
| `LARP_UPSCALER_SCALE` | `0.7` | Internal render scale (`0.7` = `1344×752` at 1080p). Set **`0.6`** (`1152×656`) or **`0.65`** for ~2–4 extra real FPS on GTX 1060/1070; try **`0.75`** (`1440×816`, `+2.5 ms`) or `0.8` on GTX 1070 Ti / 1080 / 1080 Ti. |
| `LARP_SECONDARY_MIP_BIAS` | `soft` | AMD FSR 3.1-spec `-0.515` MIP bias (eliminates `-1.515` over-sharpening and enables the native vectorized road shader `d4f7cbbbf181e452`). |
| `LARP_SHARPENING` | `0.25` | RCAS sharpening strength (`0.0`–`1.0`). `0.25` removes `0.5` pixelation and wheel/foliage micro-sparkles. |
| `LARP_NATIVE_CORNER_VS` | `1` | Lowers eligible GFX10 mesh shaders directly to 1-step `vs_6_6` Corner VS inside `larp-shader` (`>16,384` native `VS+PS` PSOs, bypassing `meshemu`). Set `0` to fall back to external `meshemu`. |
| `LARP_FRAME_GENERATOR` | `mvfg` | Pure D3D12 compute frame generator (works on any GPU without Tensor Cores). |
| `LARP_FRAME_GENERATION` | `2x` | `off`, `2x`, `3x`, `4x`. **Tip for gunfights:** if aiming feels heavy when real FPS dips below 16, try `off` for raw mouse responsiveness, or use `Run-Pascal-60Lock.cmd` (`20` cap × `3x`) for cruising. |
| `LARP_FG_TURN_RESET_RATE` | `400` | Resets MVFG when turning faster than `N` deg/sec (capped at `45°`/frame in `v0.3.0`). |
| `LARP_SWAPCHAIN_BUFFERS` / `LARP_SWAPCHAIN_MAX_LATENCY` | `4` / `4` | Waitable swapchain configuration keeping `pacer_present_ms` at `~0.17 ms` under MVFG 2×. |
| `LARP_REFLEX` | `boost` | **Keep `boost`** (and disable RTSS/MSI Afterburner hooking `vodka.exe`, as foreign latency markers interfere with Reflex). |
| `LARP_HEAP_SCATTER` | `0` | **Keep `0`.** Setting `1` cost `+1.4 to +2.2 ms/frame` on GTX 1070 in ABBA tests. |
| `LARP_DATA_DIR` / `LARP_CACHE_DIR` | *(`%LOCALAPPDATA%\larp\...` or portable `.\data` / `.\cache`)* | Uncomment and set in `Run-Pascal.cmd` to place saves (`data`) and shader caches (`cache`) on another drive with 15–20+ GB free. Keep `LARP_DATA_DIR` intact when clearing caches! |
| `LARP_DISPLAY_MODE` | `fullscreen` | `fullscreen` or `borderless`. |
| `LARP_LOG_FILE` | `last-run.log` | Lightweight runtime log (1 summary line every 5 s + hitches `> LARP_HITCH_MS`). Zero measurable FPS cost; attach to bug reports. |

> [!WARNING]
> **Switches to AVOID on Pascal (tested and proven harmful):**
> - Do **not** enable `LARP_LAZY_PIPELINES=1` (causes heavy `thin_wait_ms` compile hitches while driving).
> - Do **not** enable `LARP_ASYNC_MESH=1` (drops thousands of corner mesh draws, causing missing buildings/pop-in).
> - Do **not** enable `LARP_HEAP_SCATTER=1` or `LARP_INLINE_GRAPHICS_BIND=1` (`+1.5 to +2.2 ms` GPU regression on GP104).
> - Do **not** set `LARP_MVFG_MAX_INFLIGHT=1` (causes `17 ms / 85 ms` alternating cadence oscillation).
> - Do **not** re-add old `LARP_SKIP_PIPELINES=...` unless bisecting (causes broken indirect lighting / white car glass & headlights).

### 2. Editing `ambient-live.txt` (live lighting — no restart needed!)

`ambient-live.txt` is polled every 0.5 seconds while the game runs. Edit, save, and see changes immediately:

```ini
ambient=6        # directional bounce GI strength (higher = brighter interiors/shadows)
neutral=0        # 0 = true directional bounce GI + AO (best visuals); 2 = flatter neutral fill
chroma=1         # scrubs chromatic screen-probe artifacts on foliage edges
raymiss=1        # keeps sky reflection miss pass active
specular=0       # 0 = off (enabling specular stand-in can leave dark ghosts on moving cars)
self=0.95        # feedback damping (prevents red/pink color runaway indoors)
hue=1.6          # max per-channel saturation ratio vs luminance
calm=0.88        # temporal smoothing (prevents brightness pumping when walking/driving)
night=0.45       # minimum ambient floor outdoors at night
most=12          # upper clamp on leftover title lighting
scene=6          # caps night floor relative to slow scene luminance so nights stay natural
preset_day=6,0.9
preset_night=1,0.01
```

You can also switch between `File`, `Day / indoor`, and `Night / contrast` live inside **`F10 → Lighting preset`**. A backup of the neutral-fill profile is kept in `ambient-live-defaut.txt`.

### 3. Editing `settings.ini` and `bindings.ini`

- **`settings.ini`** (inside `LARP_DATA_DIR\7952987A\settings.ini`) — controlled live via **`F10`**. Keep Series S defaults (`default`) for LOD/culling/shadows if you want zero pop-in; lowering `small_cull_threshold` / `lod_scale` / `grass_lod` buys ~1–2 FPS at the cost of visible object pop-in.
- **`bindings.ini`** (beside `vodka.exe`) — keyboard & mouse bindings and mouse sensitivity (`sensitivity = ...`). Reloads live on save, or edit via **`F10 → Controls`**. Set the title's in-game controller scheme (**Pause → Settings → Controls**) to **`Classic`**.

---

## Known issues (`v0.3.0`)

Honest telemetry so you know what works today and what is next on the roadmap:

1. **Heavy combat / peak-scene drops (`~15 real FPS`) and remaining `~132` `meshemu` fallback meshes:**
   - While steady city traffic now runs at `20+` real FPS (`40–42 FPS` with MVFG 2×), intense gunfights and very dense intersections can still dip toward `~15` real FPS on GTX 1070 8 GB. Roughly `132` wave-tainted / groupshared mesh shaders still fall back to `meshemu`.
2. **Distant lighting pop-in / brief over-exposure & slight green tint on white lights:**
   - Under `ambient-live.txt` (`neutral=0`, `hue=1.6`, `calm=0.88`), some distant light sources can pop in brightly before settling and neutral white lighting can lean slightly green. Investigating `ambient.rs` / `ambient-live.txt` calibration for the next update.
3. **Occasional one-time PSO compile stall in unseen areas:**
   - Encountering a brand-new `graphics_no_depth` pipeline compiles synchronously once, then persists in `created-pipelines.bin` so subsequent launches pre-warm it at startup.
4. **RTSS / external overlay interference with Reflex:**
   - Exclude `vodka.exe` in RTSS / MSI Afterburner; foreign latency markers degrade Reflex pacing readings.
5. **GP104 Pascal hardware ceiling (`~123 W` avg / `138 W` peak of `165 W` TDP on GTX 1070):**
   - Remaining translated GFX10 G-buffer pixel and compute shaders (`2af15279`, `19acd330`, `7c649c42`, `5cf00dc3`, `6697dff1`, `2dc364df`) are memory-latency and register-occupancy bound on GP104. Further gains beyond `v0.3.0` target those shaders, remaining `meshemu` meshes, and lighting/stability polish.

---

## Build from source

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

---

## Credits & attribution

`deVIant-2` stands on the shoulders of the open-source `VIctory` / `larp` / `VODKA` / Pascal community. Full upstream attribution is preserved:

- **[skuza / VODKA](https://github.com/skuza-oss/vodka)** (`v0.9.2`) — core high-performance Windows x64 runtime, CPU/GPU pipeline optimizations, `larp-shader` translator, FSR 3.1/XeSS/MVFG integration, and `F10` live settings UI.
- **CheatoOfficial / PascalVODKA** — original VODKA + GTX 10 integration, launcher workflows, `ambient-live.txt` presets, and Pascal tuning.
- **[cicicitroen / pascal-gtx10](https://github.com/cicicitroen/pascal-gtx10)** — GTX 10 mesh-proxy integration, `LARP_RT_MISS` local-shadow miss forms, ambient stand-in, and Pascal fixes.
- **JamieTheAnything (`meshemu` / FF7R Mesh-Shaderless patch)** — `d3d12.dll` mesh-shader emulation proxy, `meshemu-conv`, and 1-step `Corner VS` conversion.
- **[larpcity / larp](https://github.com/larpcity/larp)** & **[Marvisak / VIctory](https://github.com/Marvisak/VIctory)** — foundational Xbox Series compatibility layer, loader, HLE runtime, and GFX10-to-DXIL recompiler.
- **Community contributors & sibling forks:** `ps5-mvfg`, `Belobug / VIctory-Belobug-AMD`, `nerofrizzy / Whiskey`, `outcome / VI-Ultrawide`, `avatarmanz / VIctory-7900XTX`, `DexNom`, `Darner`, `CNF`, and all testers of [DanShag/deVIant](https://github.com/DanShag/deVIant).

---

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE). Third-party runtime components (`D3D12` Agility SDK, AMD FidelityFX FSR, `meshemu`, DXC, SDL3) retain their respective upstream licenses.
