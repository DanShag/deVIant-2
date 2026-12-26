# deVIant-2

**Never left the game.**

![deVIant-2 — never left the game](docs/branding/banner.png)

An active continuation of [deVIant](https://github.com/DanShag/deVIant), porting the **NVIDIA Pascal (GTX 10)** non-mesh / non-RT graphics stack (`PascalVODKA` / `pascal-gtx10` / `meshemu`) onto a modern **VODKA 0.9.2** (`larp`) foundation — targeting both **console-grade image quality** and real performance on GPUs without hardware Mesh Shaders or DXR.

![Version](https://img.shields.io/badge/release-v0.2.1-brightgreen) ![Base](https://img.shields.io/badge/base-VODKA%200.9.2-blue) ![Platform](https://img.shields.io/badge/platform-Windows%20x64-blue) ![API](https://img.shields.io/badge/graphics-Direct3D%2012-blue) ![Language](https://img.shields.io/badge/language-Rust-orange) ![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)

> [!IMPORTANT]
> **No game files included.** This repository and its releases contain **zero** original game executables, assets, saves, shader caches, or proprietary SDK binaries. Supply your own legally obtained copy of the supported Xbox Series title (build `1.0.2.1`). This project is independent and not affiliated with the title's developer, publisher, Microsoft, NVIDIA, or AMD.

---

## Visual quality first (why `deVIant-2` vs `PascalVODKA`)

Raw FPS numbers are easy to inflate if you strip away geometry, lighting, and draw distance. **`deVIant-2` deliberately refuses to fake performance by downgrading the image** — visual fidelity is already noticeably ahead of older `PascalVODKA` builds, and all performance work is built on top of that baseline:

| Area | Older `PascalVODKA` (`0.7.5` defaults / tuned presets) | **`deVIant-2 v0.2.1` (`VODKA 0.9.2` base)** |
| --- | --- | --- |
| **Mesh geometry completeness** | `158–462` mesh pipelines dropped (`root signature too large`) — missing car trim, rocker panels, badges, and world props | **`0` dropped mesh pipelines** (`54-DW` per-pipeline cap restores 235+ missing mesh shaders while keeping full descriptor promotion on ~98% of pipelines) |
| **Indirect lighting & interiors** | Flat neutral fill (`neutral=2`) — washed-out / uniform shadows and flatter interiors | **True directional bounce GI + AO (`neutral=0`)** with **`0%` `radiance` failures** (`self=0.95`, `calm=0.88`, `chroma=1`, `scene=6`) — rich depth indoors and natural night atmosphere |
| **Night headlights, taillights & glass** | Shipped `LARP_SKIP_PIPELINES=...` workaround — could produce white/broken car headlights, glass, or missing indirect bounces | **No `LARP_SKIP_PIPELINES`** — clean night headlights, vehicle glass, and local-light shadows (`LARP_DROP_UNBUILT_RT=1` safely drops only unbuilt BVH walks) |
| **World LOD, culling, shadows & volumetrics** | Tuned presets cut `small_cull_threshold`, `lod_scale`, `grass_lod`, `ssro`, shadows, and volumetrics (~800–900 fewer draws, visible pop-in while driving) | **Full native Xbox Series S defaults** (`16× AF ON`, full LOD/cull/shadows/volumetrics/SSRO, zero pop-in) |
| **Upscaling & foliage** | Native or lower scale; older retired foliage shader paths | **AMD FSR 3.1.6 at `0.7` (`1344×752`)** + **4 restored foliage MS+PS pairs** (~20% faster than native translation with identical visuals) |

> **Need more FPS on a weaker GPU?** You can still trade visuals for +3–6 real FPS in one line of `Run-Pascal.cmd` (e.g. `LARP_UPSCALER_SCALE=0.6`) or `ambient-live.txt` (`neutral=2`). The default `v0.2.1` profile intentionally prioritizes **the best picture Pascal can render**, and upcoming releases focus on pushing real FPS higher **without giving up this image quality**.

---

## What's new in `v0.2.1`

- **Per-pipeline `54-DW` root-signature cap (`MESHEMU_ROOT_DWORDS = 54`):** Eliminates all `meshemu` `root signature too large` failures (`0` vs `158–462`) without forcing a global descriptor downgrade across the other 98% of pipelines.
- **1-step `Corner VS` mesh emulation + exact `dxil_store_flags`:** Bundles `d3d12.dll` (`meshemu` GTX10 pack v1.1 with Agility SDK `1.620.2` vtable hook fix) in 1-step `Corner VS` mode (`corner.txt`), preloaded via delay-load hook before mods. Exact DXIL UAV/store inspection (`shader_replace.rs`) keeps read-only shader replacements from breaking indirect corner batching (`~77–79` draws/pass instead of `~17`).
- **Fixed `State::ambient()` under `LARP_INLINE_COMPUTE_V2=1`:** Resolves inline-promoted compute UAVs/SRVs, dropping `radiance_failed` from `~74%` to **`0%`**, paired with `ambient-live.txt` (`neutral=0`).
- **4 restored foliage mesh+pixel pairs:** Fixed and un-retired `b7a81f5b+43e24028`, `adc5c689+64ea0f34`, `89a62261+6539386a`, `a6a6702e+43fc2af1`.
- **Optimized pure-D3D12 MVFG (`2×`–`3×`) & pacing:** Cooperative `12×12` LDS tile in `mvfg.hlsl` `PASS 1`, hoisted reverse-Z edge checks in `PASS 6`, zero-copy history buffer swaps, background MVFG shader prewarm during loading, relaxed pacing cadence, and background `meshemu` stub PSO warmer (**`0` `late-built` across 117M+ corner draws**).
- **GP104-verified throughput flags:** `LARP_HEAP_SCATTER=0` (`-1.41 ms` raw / `-2.16 ms` draw-normalized on GTX 1070 ABBA), `LARP_CARRIERS=1`, `LARP_INLINE_COMPUTE_V2=1`, `LARP_REFLEX=boost`, `LARP_SWAPCHAIN_BUFFERS=4`.

---

## Performance (`v0.2.1`)

### Test system

| Component | Specification |
| --- | --- |
| **CPU** | AMD Ryzen 7 5700X (8C/16T) |
| **GPU** | ASUS ROG Strix GeForce GTX 1070 OC 8 GB (GP104 Pascal, `sm_61`, P0 `1961–1974 MHz` SM / `4568 MHz` VRAM, 160–170 W PL) |
| **RAM** | 32 GB DDR4-3600 (31 GiB usable) |
| **OS / Driver** | Windows 11 x64 `26300`, NVIDIA Driver `582.78`, DirectX Agility SDK `1.620.2` |
| **Profile & settings** | Xbox Series S (`--console series-s`), `1920×1080`, **FSR 3.1.6 `0.7` (`1344×752`)** + sharpening `0.5`, **16× AF ON**, full native Series S LOD/cull/shadows/volumetrics/SSRO, `neutral=0` directional GI, **MVFG 2×** |

### Measured GTX 1070 8 GB benchmarks (Clean runs, `LARP_CARD_TIMES=0`, warm cache)

| Scenario | Draws / frame | Real FPS (frame time) | Displayed FPS (MVFG 2×) | Notes |
| --- | ---: | --- | --- | --- |
| **Reference outdoor parking lot** (settled ABBA, `E01` / `Diag_MeshProf`) | `5,540–5,770` | **`18.6–19.0 FPS`** (`52.5–53.7 ms`) | **`37–38 FPS`** | `p99 = 55.4–56.8 ms` (`17.6–18.0` real 1% low), `delta_med = 1.05–1.2 ms`, `0` hitches, `~5.7 GB` VRAM |
| **26-minute live playtest — overall** (`311` 5s windows: driving + city + gunfights) | `5,539` med (`1,087–11,496`) | **`16.9 med / 17.3 avg FPS`** (`59.3 ms` med) | **`34–35 FPS`** | `0` D3D12 errors, `0` `meshemu` `late-built` / `0` dropped across **117M** corner draws |
| **Light streets / interiors** (during 26-min playtest) | `2,000–4,000` | **`20–28 FPS`** (`35–50 ms`) | **`40–56 FPS`** | Smooth gameplay with full `neutral=0` directional lighting |
| **Dense city / heavy gunfights** (worst 10% of 26-min playtest) | `8,500–11,500` | **`10.6–13.9 FPS`** (`72–94 ms`) | **`21–28 FPS`** | Peak VRAM hits `6.55 GB` (`no_room` pressure on 8 GB) + MVFG `fg_present` stalls — see [Known issues](#known-issues) |

> Compared to frozen [deVIant v1](https://github.com/DanShag/deVIant) (`12.6–13.8` real FPS at `1280×720` on the same GTX 1070), `deVIant-2 v0.2.1` delivers **~40–50% higher real frame rates** at higher internal resolution (`1344×752`), drastically lower CPU prep (`~4.1 ms` vs `36–49 ms`), and full directional GI.

---

## Hardware requirements & GPU compatibility

### Hard runtime requirements (verified in `host.rs` & `meshemu`)

- **OS:** Windows 10 (1909+) or Windows 11 x64.
- **CPU:** x86-64-v3 CPU with **AVX2** (Intel Haswell / AMD Excavator or newer). *Note: legacy AVX1-only builds (`vodka-avx1.exe`) are not included in `v0.2.1`.*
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

## Quick start (how to run `v0.2.1`)

1. **Download and extract** `deVIant-2-v0.2.1-win64.zip` from [GitHub Releases](https://github.com/DanShag/deVIant-2/releases) to a **writable folder outside your title directory** (for example `D:\deVIant-2\`), and verify its hash against `SHA256SUMS.txt`:
   ```powershell
   Get-FileHash -Algorithm SHA256 .\deVIant-2-v0.2.1-win64.zip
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

| Variable | Default (`v0.2.1`) | What it controls & safe tuning tips |
| --- | --- | --- |
| `LARP_RESOLUTION` | `1920x1080` | Output resolution (e.g. `1920x1080`, `1600x900`, `1280x720`). |
| `LARP_UPSCALER` | `fsr` | `fsr` (AMD FSR 3.1.6, fastest and cleanest in motion on Pascal) or `xess` (needs `xess\libxess.dll`; slower and softer in motion). Never set `dlss` on GTX 10. |
| `LARP_UPSCALER_SCALE` | `0.7` | Internal render scale (`0.7` = `1344×752` at 1080p). Set **`0.6`** (`1152×656`) or **`0.65`** for ~2–4 extra real FPS on GTX 1060/1070; raise to `0.8–1.0` on GTX 1080 Ti. |
| `LARP_SHARPENING` | `0.5` | Sharpening strength (`0.0`–`1.0`). **If FSR looks pixelated / over-sharpened**, lower to **`0.25–0.35`** or switch filter to NIS (`LARP_SHARPENER=nis`, also live in `F10 → Picture → Sharpening filter`). |
| `LARP_FRAME_GENERATOR` | `mvfg` | Pure D3D12 compute frame generator (works on any GPU without Tensor Cores). |
| `LARP_FRAME_GENERATION` | `2x` | `off`, `2x`, `3x`, `4x`. **Tip for gunfights:** if aiming feels laggy when real FPS dips below 15, try `off` for raw mouse responsiveness, or use `Run-Pascal-60Lock.cmd` (`20` cap × `3x`) for cruising. |
| `LARP_FG_TURN_RESET_RATE` | `260` | Resets MVFG when turning faster than `N` deg/sec. If rapid mouse flicks in combat cause frequent MVFG resets, raise to `400–600` or comment out the line (falls back to `LARP_FG_TURN_RESET=8` deg/frame). |
| `LARP_REFLEX` | `boost` | **Keep `boost`.** Turning it `off` doubled frame-time jitter (`delta_med`) and regressed `p99` by `+2.6 ms` in A/B tests. |
| `LARP_HEAP_SCATTER` | `0` | **Keep `0`.** Setting `1` cost `+1.4 to +2.2 ms/frame` on GTX 1070 in ABBA tests. |
| `LARP_COPY_SLAB_BUDGET` / `LARP_COPY_SLAB_BINS` | *(unset)* | Optional VRAM saver for 6–8 GB cards during long sessions: add `set "LARP_COPY_SLAB_BUDGET=1"` and `set "LARP_COPY_SLAB_BINS=1"` to keep the `Copies` pool bounded under VRAM pressure. |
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

## Known issues (`v0.2.1`)

Honest telemetry so you know what works today and what is next on the roadmap:

1. **Dense city & gunfight drops (`10.6–13.9 real FPS`) and combat feel under MVFG 2×:**
   - When scene complexity surges to `8,500–11,500` draws/frame (dense city intersections / firefights), GP104 drops to `11–14` real FPS.
   - In intense gunfights, `dlssfg.rs` (`fg_present_ms` spikes up to `30–55 ms`, `pacer_present_ms` up to `28–33 ms`) combined with rapid-flick `turn_resets` (`LARP_FG_TURN_RESET_RATE=260`) makes mouse aiming feel heavy/jerky compared to native rendering. **Workaround:** disable MVFG (`LARP_FRAME_GENERATION=off`) or raise `LARP_FG_TURN_RESET_RATE` during heavy gunfights.
2. **8 GB VRAM pressure in long sessions (`20+ min`):**
   - On 8 GB cards, prolonged driving across districts pushes local VRAM to `~6.55 GB` (`Copies` pool up to `669 MB`, plus `256 MB` scratch held by `meshemu` for two-step fallback shader `cae7b38c...`), triggering `no_room` streaming pressure and PCIe spill drops. **Workaround:** add `LARP_COPY_SLAB_BUDGET=1` + `LARP_COPY_SLAB_BINS=1` in `Run-Pascal.cmd`.
3. **FSR `0.7` + RCAS `0.5` pixelation / micro-speckles:**
   - At `0.7` scale, sharpening `0.5` exaggerates aliasing and bright micro-speckles on wheel spokes / rocker panels. **Workaround:** lower `LARP_SHARPENING` to `0.25–0.35` or switch to `NIS` in `F10`.
4. **Occasional one-time PSO compile freeze in new areas:**
   - Encountering a brand-new pipeline never seen during startup preload compiles synchronously once (recorded up to `1.4 s` once during a 26-min session), then gets saved to `created-pipelines.bin` so future runs pre-warm it at startup.
5. **GPU power underutilization (`~117–120 W` of `165 W` TDP on GTX 1070):**
   - Heavy register pressure in translated G-buffer pixel shaders (`2af15279`, `19acd330`, etc.) and 384-vertex `Corner VS` mesh emulation stall Pascal SMs on memory/occupancy. Selective Pascal shader profiles, native `ROAD_MATERIAL` (`d4f7cbbbf181e452`), `ambient.rs` shader optimization, and deeper `larp-shader` / `Corner VS` improvements are the focus of upcoming releases.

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
