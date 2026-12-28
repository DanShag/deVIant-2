//! The layer's own frame generation from the title's motion vectors and depth: the third of [`crate::dlssfg`]'s
//! generators, beside NVIDIA's and AMD's. It needs neither vendor's runtime, so it runs on any card, and it generates
//! one to five frames to each of the title's (2x to 6x).
//!
//! Ported from the frame generator written for the PS5 version of the same title (`mvfg.hlsl` says where from). Its
//! rules were tuned there against real frames: B's texels are carried to the time being generated (the nearest wins a
//! place), the gaps that leaves get their motion from a pyramid fill checked against A's own motion, and each pixel of
//! the generated frame is taken from A and B where both see it, from the one that does where only one does, and from
//! the same place in both where the title's motion does not describe what is shown (shading that stays in place on
//! screen, text outside the interface plane).
//!
//! It is given what FSR's generation is given ([`Frame`]) and keeps the rest itself: the frame before's picture,
//! depth and motion vectors, copied at the end of each generation into textures of its own. The first frame after it
//! is made, or after a reset, has no frame before: the generated frames are the title's picture.
//!
//! The passes are recorded on [`crate::dlssfg`]'s list, with a root signature, pipelines and a shader-visible heap of
//! their own; the shaders are compiled by `D3DCompile` when the first context is made (`crate::host::compile`,
//! cs_5_1). A failure there makes no context, and [`crate::dlssfg`] says why.
//!
//! [`interface`] is a pass of the same shader for any generator given the title's picture without its interface
//! ([`crate::hudless`]): it puts the interface back, unmoved, over the frames generated from such pictures.

use std::any::Any;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::transition;

const SOURCE: &str = include_str!("mvfg.hlsl");

/// The most frames generated to one of the title's.
pub(crate) const MOST: u32 = 5;

/// Pyramid levels below the render size (7 textures in all).
const LEVELS: usize = 6;

/// Descriptors in one generated frame's table: t0-t5, then u0 (dilated motion), u1 (keys), u2-u8 (the levels),
/// u9 (the output).
const TABLE: u32 = 16;
const SRVS: u32 = 6;

/// Tables in our heap, used as a ring: each lasts until its list has run.
const TABLES: u32 = 96;
type OutputTables = smallvec::SmallVec<[D3D12_GPU_DESCRIPTOR_HANDLE; 8]>;

#[test]
fn output_tables_stay_inline_and_keep_order() {
    let mut t = OutputTables::new();
    for ptr in 0..u64::from(MOST) {
        t.push(D3D12_GPU_DESCRIPTOR_HANDLE { ptr });
    }
    assert!(!t.spilled());
    assert!(t.iter().map(|h| h.ptr).eq(0..u64::from(MOST)));
}

/// The constants' 32-bit values (`Constants` in the shader).
const CONSTANTS: u32 = 16;

/// The passes, by the shader's PASS number.
const CLEAR: usize = 0;
const PREP: usize = 1;
const KEYS: usize = 2;
const SCATTER: usize = 3;
const DOWN: usize = 4;
const UP: usize = 5;
const RESOLVE: usize = 6;
const INTERFACE: usize = 7;
const DOWN2: usize = 8;
const UP2: usize = 9;
const PASSES: usize = 8;

/// Fast MVFG compute path (`LARP_MVFG_FAST`, default on): SDR/HDR shader specialization,
/// `GatherRed` depth edge check, `PREP`+`CLEAR` overlap, and fused 2-level pyramid passes.
fn parse_fast_mvfg(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn fast_mvfg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_fast_mvfg(std::env::var("LARP_MVFG_FAST").ok().as_deref());
        tracing::info!(on, "MVFG fast compute path (LARP_MVFG_FAST)");
        on
    })
}

// The shader's flags.
const F_DEPTH_INVERTED: u32 = 1;
const F_HDR: u32 = 2;
const F_SHOW_B: u32 = 4;

/// The rules turned off for comparing, as the shader's flag bits: `LARP_MVFG_OFF`, names separated by commas
/// (nogap, noedge, noshade, nocore, noboth, nofringe), and `mvflip` for vectors that point the other way.
fn switches() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let Ok(list) = std::env::var("LARP_MVFG_OFF") else { return 0 };
        let mut flags = 0;
        for name in list.split(',').map(str::trim) {
            flags |= match name {
                "nogap" => 8,
                "noedge" => 16,
                "noshade" => 32,
                "nocore" => 64,
                "noboth" => 128,
                "mvflip" => 256,
                "nofringe" => 0x8000_0000,
                _ => 0,
            };
        }
        if flags != 0 {
            tracing::info!(flags = format_args!("{flags:#x}"), "MVFG frame generation: rules off by LARP_MVFG_OFF={list}");
        }
        flags
    })
}

/// `Constants` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    rsz: [u32; 2],
    rsz_a: [u32; 2],
    osz: [u32; 2],
    vscale: [f32; 2],
    vscale_a: [f32; 2],
    t: f32,
    level: u32,
    flags: u32,
    near: f32,
    far: f32,
    pad: u32,
}
const _: () = assert!(size_of::<Constants>() == CONSTANTS as usize * 4);

/// What one generation is given.
pub(crate) struct Frame<'a> {
    /// Our copies of the frame's depth and motion vectors, in the state of a shader's read outside the pixel stage.
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    /// Optional shared owner that keeps `depth` and `vectors` immutable in their pool while held as the next
    /// frame's history. When `Some`, MVFG swaps references zero-copy instead of copying both textures every frame,
    /// returning the displaced previous owner for the caller to retire behind its command list's fence.
    pub inputs_hold: Option<Arc<dyn Any + Send + Sync>>,
    /// The title's picture, in the same state; and the generated ones' textures, in the state of unordered access.
    /// Each is left as it was.
    pub picture: &'a ID3D12Resource,
    /// Optional shared owner that keeps `picture` immutable while held as the next frame's history (`frameA`).
    /// When `Some`, MVFG swaps picture references zero-copy instead of issuing a full-frame `CopyResource`
    /// every frame, returning the displaced previous owner for fence-guarded retirement.
    pub picture_hold: Option<Arc<dyn Any + Send + Sync>>,
    /// The state `picture` rests in between calls when `picture_hold` is `Some`. If this state already includes
    /// `NON_PIXEL_SHADER_RESOURCE`, reading the borrowed history picture needs zero barriers; otherwise MVFG
    /// brackets `picture_rest -> NON_PIXEL_SHADER_RESOURCE -> picture_rest` around its dispatches.
    pub picture_rest: D3D12_RESOURCE_STATES,
    pub outputs: &'a [ID3D12Resource],
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    /// The part of the depth and motion vectors in use, and the vectors' scale to its pixels.
    pub render: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// The two plane distances, in the title's order.
    pub planes: [f32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
}

/// The root signature, the pipelines and the heap, made once for the run.
struct Shared {
    root: ID3D12RootSignature,
    pipelines: Vec<ID3D12PipelineState>,
    fast: bool,
    down2: Option<ID3D12PipelineState>,
    up2: Option<ID3D12PipelineState>,
    resolve_hdr: Option<ID3D12PipelineState>,
    interface_hdr: Option<ID3D12PipelineState>,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| Shared::new(device)).as_ref().map_err(Clone::clone)
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Shared, String> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SRVS, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, TABLE - SRVS, SRVS),
        ];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the description points at the live parameters, ranges and sampler; the blob's bytes are used
        // before it is dropped; plain heap creation and queries.
        let (root, views) = unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).map_err(|e| format!("its root signature ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: TABLE * TABLES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its heap ({e})"))?;
            (root, views)
        };
        let started = std::time::Instant::now();
        let fast = fast_mvfg();
        let compile_pso = |label: &str, defines: &str| -> Result<ID3D12PipelineState, String> {
            let source = format!("{defines}{SOURCE}");
            let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| format!("{label} did not compile ({e})"))?;
            // SAFETY: the description points at the live code and root signature through the call.
            unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("{label}'s pipeline ({e})"))
        };
        let mut pipelines = Vec::with_capacity(PASSES);
        for pass in 0..PASSES {
            let defines = if fast {
                format!("#define PASS {pass}\n#define MVFG_FAST 1\n#define MVFG_HDR 0\n")
            } else {
                format!("#define PASS {pass}\n")
            };
            pipelines.push(compile_pso(&format!("its pass {pass}"), &defines)?);
        }
        let (down2, up2, resolve_hdr, interface_hdr) = if fast {
            (
                Some(compile_pso("its fused down2 pass", "#define PASS 8\n#define MVFG_FAST 1\n")?),
                Some(compile_pso("its fused up2 pass", "#define PASS 9\n#define MVFG_FAST 1\n")?),
                Some(compile_pso("its resolve HDR pass", "#define PASS 6\n#define MVFG_FAST 1\n#define MVFG_HDR 1\n")?),
                Some(compile_pso("its interface HDR pass", "#define PASS 7\n#define MVFG_FAST 1\n#define MVFG_HDR 1\n")?),
            )
        } else {
            (None, None, None, None)
        };
        tracing::info!(ms = started.elapsed().as_millis() as u64, fast, "MVFG frame generation: {PASSES} passes compiled");
        // SAFETY: plain queries of a live heap and device.
        unsafe {
            Ok(Shared {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                root,
                pipelines,
                fast,
                down2,
                up2,
                resolve_hdr,
                interface_hdr,
                next: AtomicU32::new(0),
            })
        }
    }
}

/// Zero-copy reference to the previous frame's pooled depth and motion-vector copies, pinned by `hold` until
/// replaced and returned to the caller for fence-guarded retirement.
struct BorrowedInputs {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    hold: Arc<dyn Any + Send + Sync>,
}

/// Zero-copy reference to the previous frame's picture (ping-pong `kept[2]` or pooled `hudless`), pinned by
/// `hold` until displaced and retired behind the command list's fence.
struct BorrowedPicture {
    picture: ID3D12Resource,
    hold: Arc<dyn Any + Send + Sync>,
    rest: D3D12_RESOURCE_STATES,
}

/// Pre-compiles MVFG's eight compute passes off the gameplay present thread so the
/// first generated frame does not stall for ~850 ms inside `D3DCompile`.
pub(crate) fn prewarm(device: &ID3D12Device) {
    let _ = shared(device);
}

/// The frame before: our copy of its picture (zero-copy when the caller passes [`Frame::picture_hold`], else our
/// own copy), its depth and motion vectors (zero-copy when the caller passes [`Frame::inputs_hold`], else our
/// own copies), the part of the latter in use and their scale; `valid` once a generation has recorded them.
struct History {
    picture: Option<ID3D12Resource>,
    borrowed_picture: Option<BorrowedPicture>,
    borrowed: Option<BorrowedInputs>,
    depth: Option<ID3D12Resource>,
    vectors: Option<ID3D12Resource>,
    render: [u32; 2],
    vectors_scale: [f32; 2],
    valid: bool,
}

/// A frame generation context: for pictures of one size and format, and inputs of one render size at most.
pub(crate) struct Context {
    size: [u32; 2],
    format: DXGI_FORMAT,
    render: [u32; 2],
    dilated: ID3D12Resource,
    keys: ID3D12Resource,
    levels: Vec<ID3D12Resource>,
    level_size: Vec<[u32; 2]>,
    history: Mutex<History>,
    /// The card memory it took, in bytes.
    pub(crate) memory: u64,
}

// SAFETY: D3D12 objects are free-threaded; the history is behind its lock.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

fn heap_default() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
}

fn make_resource(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, what: &str) -> Result<ID3D12Resource, String> {
    let host = crate::host::host().ok_or("no host device")?;
    let heap = heap_default();
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a resource.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) }
        .map_err(|e| format!("{what} could not be made ({e})"))?;
    let made = made.ok_or_else(|| format!("{what} could not be made"))?;
    crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &made);
    Ok(made)
}

fn texture_desc(size: [u32; 2], format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    }
}

/// The state our history copies rest in: a shader's read outside the pixel stage, as the inputs.
const HISTORY_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// A format a shader can read a texture of `format` through: depth formats and typeless ones by their data.
fn read_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        other => other,
    }
}

/// A format the generated pictures can be written through (no sRGB storage).
fn write_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match read_format(format) {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

pub(crate) struct Generation {
    pub retired: Option<Box<dyn Any + Send>>,
    pub history_only: bool,
}

fn needs_history(valid: bool, inputs: bool, picture: bool, reset: bool) -> bool {
    reset || !(valid && inputs && picture)
}

impl Context {
    /// A context for pictures of `size` and `format`, from inputs of `render` at most.
    pub(crate) fn make(size: [u32; 2], format: DXGI_FORMAT, render: [u32; 2]) -> Result<Context, String> {
        let host = crate::host::host().ok_or("no host device")?;
        shared(&host.device)?;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dilated = make_resource(&texture_desc(render, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "the dilated motion")?;
        let elements = u64::from(render[0].max(1)) * u64::from(render[1].max(1));
        let keys_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: elements * 4,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: uav,
            ..Default::default()
        };
        let keys = make_resource(&keys_desc, state, "the scatter keys")?;
        let mut levels = Vec::with_capacity(LEVELS + 1);
        let mut level_size = Vec::with_capacity(LEVELS + 1);
        let mut s = render;
        for l in 0..=LEVELS {
            if l > 0 {
                s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
            }
            levels.push(make_resource(&texture_desc(s, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "a motion level")?);
            level_size.push(s);
        }
        let memory = 8 * u64::from(render[0]) * u64::from(render[1]) * 2 + elements * 4;
        Ok(Context {
            size,
            format,
            render,
            dilated,
            keys,
            levels,
            level_size,
            history: Mutex::new(History {
                picture: None,
                borrowed_picture: None,
                borrowed: None,
                depth: None,
                vectors: None,
                render: [0, 0],
                vectors_scale: [0.0, 0.0],
                valid: false,
            }),
            memory,
        })
    }

    /// Records the generation of `f.outputs.len()` frames between the frame before and `f`'s picture on `list`,
    /// at even steps. Returns an optional previously-held zero-copy input handle that the caller must keep alive
    /// until `list` finishes on the GPU.
    pub(crate) fn generate(
        &self,
        list: &ID3D12GraphicsCommandList,
        f: &Frame,
    ) -> Result<Generation, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let shared = shared(device)?;
        if f.size != self.size || f.format != self.format || f.render[0] > self.render[0] || f.render[1] > self.render[1] {
            return Err(format!(
                "the frame ({}x{} format {}, render {}x{}) does not fit the context",
                f.size[0], f.size[1], f.format.0, f.render[0], f.render[1]
            ));
        }
        let count = f.outputs.len().min(MOST as usize);
        if count == 0 {
            return Err("MVFG requires at least one output".into());
        }
        let mut history = self.history.lock().unwrap_or_else(|e| e.into_inner());
        let zero_copy_inputs = f.inputs_hold.is_some();
        let zero_copy_picture = f.picture_hold.is_some();
        // Perform all mutable updates to `history` before taking shared references.
        if zero_copy_inputs {
            // Release any unused owned scratch copies if a caller ever transitions to zero-copy.
            history.depth = None;
            history.vectors = None;
        } else {
            history.borrowed = None;
            // Fallback when the caller provides no shared pool owner: own scratch copies made again on shape change.
            let like = |r: &ID3D12Resource| {
                // SAFETY: a live resource.
                let mut d = unsafe { r.GetDesc() };
                d.Alignment = 0;
                d.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
                d
            };
            let fits = |ours: &Option<ID3D12Resource>, theirs: &ID3D12Resource| {
                ours.as_ref().is_some_and(|o| {
                    // SAFETY: live resources.
                    let (a, b) = unsafe { (o.GetDesc(), theirs.GetDesc()) };
                    (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
                })
            };
            if !fits(&history.depth, f.depth) || !fits(&history.vectors, f.vectors) {
                history.depth = Some(make_resource(&like(f.depth), HISTORY_REST, "the depth before")?);
                history.vectors = Some(make_resource(&like(f.vectors), HISTORY_REST, "the motion vectors before")?);
                history.valid = false;
            }
        }
        if zero_copy_picture {
            history.picture = None;
        } else {
            history.borrowed_picture = None;
            if history.picture.is_none() {
                history.picture = Some(make_resource(
                    &texture_desc(self.size, self.format, D3D12_RESOURCE_FLAG_NONE),
                    HISTORY_REST,
                    "the picture before",
                )?);
                history.valid = false;
            }
        }
        let (depth_a, vectors_a, has_inputs_a) = if zero_copy_inputs {
            match history.borrowed.as_ref() {
                Some(prev) => (&prev.depth, &prev.vectors, true),
                // First frame: `show_b` is forced below so t4/t5 are never read, only bound validly.
                None => (f.depth, f.vectors, false),
            }
        } else {
            let (Some(d), Some(v)) = (history.depth.as_ref(), history.vectors.as_ref()) else {
                return Err("no copies of the frame before".to_owned());
            };
            (d, v, history.valid)
        };
        let (picture_a, picture_a_transition, has_picture_a) = if zero_copy_picture {
            match history.borrowed_picture.as_ref() {
                Some(prev) => {
                    let needs = (prev.rest.0 & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0;
                    (&prev.picture, needs.then_some(prev.rest), true)
                }
                None => (f.picture, None, false),
            }
        } else {
            let Some(pic) = history.picture.as_ref() else {
                return Err("no copy of the picture before".to_owned());
            };
            (pic, None, history.valid)
        };
        let show_b = needs_history(history.valid, has_inputs_a, has_picture_a, f.reset);
        let mut flags = switches();
        if f.depth_inverted {
            flags |= F_DEPTH_INVERTED;
        }
        if read_format(f.format) == DXGI_FORMAT_R16G16B16A16_FLOAT {
            flags |= F_HDR;
        }
        if show_b {
            flags |= F_SHOW_B;
        }
        let a_render = if history.valid { history.render } else { f.render };
        let a_scale = if history.valid { history.vectors_scale } else { f.vectors_scale };
        let base = Constants {
            rsz: [f.render[0].max(1), f.render[1].max(1)],
            rsz_a: [a_render[0].max(1), a_render[1].max(1)],
            osz: f.size,
            vscale: f.vectors_scale,
            vscale_a: a_scale,
            t: 0.5,
            level: 0,
            flags,
            near: f.planes[0],
            far: f.planes[1],
            pad: 0,
        };

        // The tables: one per generated frame, alike but for the output.
        let first = shared.next.fetch_add(count as u32, Relaxed);
        let srv = |resource: &ID3D12Resource, format: DXGI_FORMAT, at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: read_format(format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            // SAFETY: a live resource and a slot of our heap.
            unsafe { device.CreateShaderResourceView(resource, Some(&desc), at) };
        };
        let uav_tex = |resource: &ID3D12Resource, format: DXGI_FORMAT, at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            // SAFETY: a live resource and a slot of our heap.
            unsafe { device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&desc), at) };
        };
        let format_of = |r: &ID3D12Resource| {
            // SAFETY: a live resource.
            unsafe { r.GetDesc() }.Format
        };
        // Current and history resources are identical for all interpolation phases.
        let formats = [
            format_of(f.depth),
            format_of(f.vectors),
            format_of(depth_a),
            format_of(vectors_a),
        ];
        let mut tables = OutputTables::new();
        for k in 0..count {
            let slot = (first + k as u32) % TABLES * TABLE;
            let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
            srv(picture_a, f.format, cpu(0));
            srv(f.picture, f.format, cpu(1));
            srv(f.depth, formats[0], cpu(2));
            srv(f.vectors, formats[1], cpu(3));
            srv(depth_a, formats[2], cpu(4));
            srv(vectors_a, formats[3], cpu(5));
            uav_tex(&self.dilated, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(6));
            let keys = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: self.render[0].max(1) * self.render[1].max(1),
                        ..Default::default()
                    },
                },
            };
            // SAFETY: a live buffer and a slot of our heap.
            unsafe { device.CreateUnorderedAccessView(&self.keys, None::<&ID3D12Resource>, Some(&keys), cpu(7)) };
            for (l, level) in self.levels.iter().enumerate() {
                uav_tex(level, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(8 + l as u32));
            }
            uav_tex(&f.outputs[k], write_format(f.format), cpu(15));
            tables.push(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) });
        }

        let groups = |s: [u32; 2]| (s[0].div_ceil(8), s[1].div_ceil(8));
        let is_hdr = (flags & F_HDR) != 0;
        // SAFETY: an open list; our heap, root signature and pipelines, live for the run; tables written above;
        // resources that live at least as long as the list (the context's, kept by the caller until its lists have
        // run; the caller's inputs and pictures, likewise).
        unsafe {
            let dispatch = |pass: usize, table: D3D12_GPU_DESCRIPTOR_HANDLE, c: &Constants, size: [u32; 2]| {
                let pso = match pass {
                    DOWN2 => shared.down2.as_ref().expect("DOWN2 pipeline missing"),
                    UP2 => shared.up2.as_ref().expect("UP2 pipeline missing"),
                    RESOLVE => shared
                        .resolve_hdr
                        .as_ref()
                        .filter(|_| is_hdr)
                        .unwrap_or(&shared.pipelines[RESOLVE]),
                    p => &shared.pipelines[p],
                };
                list.SetPipelineState(pso);
                list.SetComputeRoot32BitConstants(0, CONSTANTS, (c as *const Constants).cast(), 0);
                list.SetComputeRootDescriptorTable(1, table);
                let (x, y) = groups(size);
                list.Dispatch(x, y, 1);
            };
            if let Some(rest) = picture_a_transition {
                list.ResourceBarrier(&[transition(picture_a, rest, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            }
            list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
            list.SetComputeRootSignature(&shared.root);
            for_each_generate_step_mode(show_b, count, shared.fast, |step| {
                let mut c = base;
                if let Some(k) = step.frame_index {
                    c.t = (k + 1) as f32 / (count + 1) as f32;
                }
                c.level = step.level as u32;
                let size = match step.size_kind {
                    SizeKind::Render => f.render,
                    SizeKind::Output => f.size,
                    SizeKind::Level(l) => self.level_size[l],
                };
                emit_uav_barriers(list, &step.pre_barriers, |t| resolve_target(self, f, t));
                dispatch(step.pass, tables[step.table_index], &c, size);
                emit_uav_barriers(list, &step.post_barriers, |t| resolve_target(self, f, t));
            });
            if let Some(rest) = picture_a_transition {
                list.ResourceBarrier(&[transition(picture_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, rest)]);
            }
            // This frame becomes the frame before. Picture, depth, and motion vectors all swap zero-copy when
            // the caller provides shared owners (`picture_hold` / `inputs_hold`), avoiding full-frame
            // CopyResource calls and barrier pairs every frame.
            let copy = |from: &ID3D12Resource, to: &ID3D12Resource| {
                list.ResourceBarrier(&[
                    transition(from, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(to, HISTORY_REST, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                list.CopyResource(to, from);
                list.ResourceBarrier(&[
                    transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    transition(to, D3D12_RESOURCE_STATE_COPY_DEST, HISTORY_REST),
                ]);
            };
            if !zero_copy_picture && let Some(dst_pic) = history.picture.as_ref() {
                copy(f.picture, dst_pic);
            }
            if !zero_copy_inputs {
                copy(f.depth, depth_a);
                copy(f.vectors, vectors_a);
            }
        }
        let retired_inputs = f.inputs_hold.as_ref().and_then(|hold| {
            history
                .borrowed
                .replace(BorrowedInputs { depth: f.depth.clone(), vectors: f.vectors.clone(), hold: hold.clone() })
                .map(|old| old.hold)
        });
        let retired_picture = f.picture_hold.as_ref().and_then(|hold| {
            history
                .borrowed_picture
                .replace(BorrowedPicture { picture: f.picture.clone(), hold: hold.clone(), rest: f.picture_rest })
                .map(|old| old.hold)
        });
        let retired: Option<Box<dyn Any + Send>> = match (retired_inputs, retired_picture) {
            (None, None) => None,
            (Some(a), None) => Some(Box::new(a)),
            (None, Some(b)) => Some(Box::new(b)),
            (Some(a), Some(b)) => Some(Box::new((a, b))),
        };
        history.render = f.render;
        history.vectors_scale = f.vectors_scale;
        history.valid = true;
        Ok(Generation { retired, history_only: show_b })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum UavTarget {
    Dilated,
    Keys,
    Level(usize),
    Output(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizeKind {
    Render,
    Output,
    Level(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DispatchStep {
    pass: usize,
    table_index: usize,
    frame_index: Option<usize>,
    level: usize,
    size_kind: SizeKind,
    pre_barriers: smallvec::SmallVec<[UavTarget; 8]>,
    post_barriers: smallvec::SmallVec<[UavTarget; 8]>,
}

#[cfg(test)]
fn for_each_generate_step(show_b: bool, count: usize, emit: impl FnMut(DispatchStep)) {
    for_each_generate_step_mode(show_b, count, false, emit);
}

fn for_each_generate_step_mode(show_b: bool, count: usize, fast: bool, mut emit: impl FnMut(DispatchStep)) {
    if !show_b {
        emit(DispatchStep {
            pass: PREP,
            table_index: 0,
            frame_index: None,
            level: 0,
            size_kind: SizeKind::Render,
            // Close frame N's KEYS/SCATTER UAV reads of `dilated` before frame N+1's PREP writes it.
            pre_barriers: smallvec::smallvec![UavTarget::Dilated],
            // Under fast mode, defer Dilated's post-barrier to KEYS(k=0) so PREP overlaps with CLEAR(k=0).
            post_barriers: if fast { smallvec::SmallVec::new() } else { smallvec::smallvec![UavTarget::Dilated] },
        });
    }
    for k in 0..count {
        if !show_b {
            emit(DispatchStep {
                pass: CLEAR,
                table_index: k,
                frame_index: Some(k),
                level: 0,
                size_kind: SizeKind::Render,
                pre_barriers: smallvec::SmallVec::new(),
                post_barriers: smallvec::smallvec![UavTarget::Keys, UavTarget::Level(0)],
            });
            let keys_pre = if fast && k == 0 {
                smallvec::smallvec![UavTarget::Dilated]
            } else {
                smallvec::SmallVec::new()
            };
            emit(DispatchStep {
                pass: KEYS,
                table_index: k,
                frame_index: Some(k),
                level: 0,
                size_kind: SizeKind::Render,
                pre_barriers: keys_pre,
                post_barriers: smallvec::smallvec![UavTarget::Keys],
            });
            emit(DispatchStep {
                pass: SCATTER,
                table_index: k,
                frame_index: Some(k),
                level: 0,
                size_kind: SizeKind::Render,
                pre_barriers: smallvec::SmallVec::new(),
                post_barriers: smallvec::smallvec![UavTarget::Level(0)],
            });
            if fast {
                debug_assert_eq!(LEVELS % 2, 0);
                for l in (0..LEVELS).step_by(2) {
                    let mut pre_barriers = smallvec::SmallVec::new();
                    if l == 0 {
                        // Close previous iteration / previous frame UP2 reads before DOWN2 writes `levels[1..=LEVELS]`.
                        pre_barriers.extend((1..=LEVELS).map(UavTarget::Level));
                    }
                    emit(DispatchStep {
                        pass: DOWN2,
                        table_index: k,
                        frame_index: Some(k),
                        level: l,
                        size_kind: SizeKind::Level(l + 1),
                        pre_barriers,
                        post_barriers: smallvec::smallvec![UavTarget::Level(l + 1), UavTarget::Level(l + 2)],
                    });
                }
                for l in (0..LEVELS).step_by(2).rev() {
                    let mut pre_barriers = smallvec::SmallVec::new();
                    if l == LEVELS - 2 {
                        // Close DOWN2's UAV reads of even levels `0, 2, 4` before UP2 writes them.
                        pre_barriers.extend((0..LEVELS).step_by(2).map(UavTarget::Level));
                    }
                    emit(DispatchStep {
                        pass: UP2,
                        table_index: k,
                        frame_index: Some(k),
                        level: l,
                        size_kind: SizeKind::Level(l),
                        pre_barriers,
                        post_barriers: smallvec::smallvec![UavTarget::Level(l)],
                    });
                }
            } else {
                for l in 0..LEVELS {
                    let mut pre_barriers = smallvec::SmallVec::new();
                    if l == 0 {
                        // Close previous iteration / previous frame UP reads before DOWN writes `levels[1..=LEVELS]`.
                        pre_barriers.extend((1..=LEVELS).map(UavTarget::Level));
                    }
                    emit(DispatchStep {
                        pass: DOWN,
                        table_index: k,
                        frame_index: Some(k),
                        level: l,
                        size_kind: SizeKind::Level(l + 1),
                        pre_barriers,
                        post_barriers: smallvec::smallvec![UavTarget::Level(l + 1)],
                    });
                }
                for l in (0..LEVELS).rev() {
                    let mut pre_barriers = smallvec::SmallVec::new();
                    if l == LEVELS - 1 {
                        // Close DOWN's UAV reads of `levels[0..LEVELS]` before UP writes them.
                        pre_barriers.extend((0..LEVELS).map(UavTarget::Level));
                    }
                    emit(DispatchStep {
                        pass: UP,
                        table_index: k,
                        frame_index: Some(k),
                        level: l,
                        size_kind: SizeKind::Level(l),
                        pre_barriers,
                        post_barriers: smallvec::smallvec![UavTarget::Level(l)],
                    });
                }
            }
        }
        let mut post_barriers = smallvec::smallvec![UavTarget::Output(k)];
        if !show_b {
            // Close both cross-iteration (k -> k+1) and cross-frame (N -> N+1) WAR hazards on `keys` and `levels[0]`
            // before the next CLEAR writes them.
            post_barriers.push(UavTarget::Keys);
            post_barriers.push(UavTarget::Level(0));
        }
        emit(DispatchStep {
            pass: RESOLVE,
            table_index: k,
            frame_index: Some(k),
            level: 0,
            size_kind: SizeKind::Output,
            pre_barriers: smallvec::SmallVec::new(),
            post_barriers,
        });
    }
}

fn resolve_target<'a>(ctx: &'a Context, frame: &'a Frame<'a>, target: UavTarget) -> &'a ID3D12Resource {
    match target {
        UavTarget::Dilated => &ctx.dilated,
        UavTarget::Keys => &ctx.keys,
        UavTarget::Level(l) => &ctx.levels[l],
        UavTarget::Output(k) => &frame.outputs[k],
    }
}

/// SAFETY: `list` must be open and every resource returned by `resolve` must live through this call.
unsafe fn emit_uav_barriers<'a>(
    list: &ID3D12GraphicsCommandList,
    targets: &[UavTarget],
    resolve: impl Fn(UavTarget) -> &'a ID3D12Resource,
) {
    if targets.is_empty() {
        return;
    }
    let barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 8]> =
        targets.iter().map(|&target| crate::host::uav_barrier_for(resolve(target))).collect();
    // SAFETY: caller guarantees `list` is open and borrowed resources live through this call.
    unsafe { list.ResourceBarrier(&barriers) };
}

fn interface_barrier_outputs(output_count: usize) -> impl Iterator<Item = usize> {
    0..output_count
}

/// Whether [`interface`] can run: its shader compiled (the first call compiles it).
#[allow(dead_code)]
pub(crate) fn interface_ready() -> bool {
    crate::host::host().is_some_and(|host| shared(&host.device).is_ok())
}

/// Records on `list` the title's interface put back over `outputs`, frames generated from its pictures without it:
/// where `picture` (the title's) and `hudless` (the same before the interface was drawn, [`crate::hudless`]) differ,
/// `picture`'s, unmoved, so the interface does not move with the scene. `picture` and `hudless` of `size` and
/// `format`, in the state of a shader's read outside the pixel stage; the outputs in that of unordered access; each
/// left as it was. Called immediately after [`Context::generate`] (which already closed `outputs`' UAV writes) and
/// immediately before transitioning `outputs` out of `UNORDERED_ACCESS`, avoiding two redundant UAV flushes under
/// `LARP_MVFG_FAST=1`. Err: what failed.
pub(crate) fn interface_after_generate(
    list: &ID3D12GraphicsCommandList,
    picture: &ID3D12Resource,
    hudless: &ID3D12Resource,
    outputs: &[ID3D12Resource],
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Result<(), String> {
    let emit_barriers = !fast_mvfg();
    let host = crate::host::host().ok_or("no host device")?;
    let device = &host.device;
    let shared = shared(device)?;
    // SAFETY: live resources.
    let (a, b) = unsafe { (picture.GetDesc(), hudless.GetDesc()) };
    if (a.Width, a.Height) != (b.Width, b.Height) || read_format(a.Format) != read_format(b.Format) {
        return Err(format!(
            "the picture ({}x{} format {}) and the one without the interface ({}x{} format {}) differ",
            a.Width, a.Height, a.Format.0, b.Width, b.Height, b.Format.0
        ));
    }
    if outputs.is_empty() {
        return Ok(());
    }
    let mut flags = 0;
    if read_format(format) == DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= F_HDR;
    }
    let constants = Constants { osz: size, flags, ..Default::default() };
    // One table a frame: t0 the picture, t1 the one without the interface, u9 the frame; the pass reads no other.
    let first = shared.next.fetch_add(outputs.len() as u32, Relaxed);
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: read_format(format),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: write_format(format),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let mut tables = OutputTables::new();
    for (k, output) in outputs.iter().enumerate() {
        let slot = (first + k as u32) % TABLES * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
        // SAFETY: live resources and slots of our heap.
        unsafe {
            device.CreateShaderResourceView(picture, Some(&srv), cpu(0));
            device.CreateShaderResourceView(hudless, Some(&srv), cpu(1));
            device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&uav), cpu(15));
        }
        tables.push(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) });
    }
    let barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 8]> = if emit_barriers {
        interface_barrier_outputs(outputs.len()).map(|k| crate::host::uav_barrier_for(&outputs[k])).collect()
    } else {
        smallvec::SmallVec::new()
    };
    let interface_pso = shared
        .interface_hdr
        .as_ref()
        .filter(|_| (flags & F_HDR) != 0)
        .unwrap_or(&shared.pipelines[INTERFACE]);
    // SAFETY: an open list; our heap, root signature and pipeline, live for the run; tables written above; the
    // caller's resources live until the list has run.
    unsafe {
        if !barriers.is_empty() {
            // (the generator's writes to the frames finished before they are read here)
            list.ResourceBarrier(&barriers);
        }
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(interface_pso);
        list.SetComputeRoot32BitConstants(0, CONSTANTS, (&constants as *const Constants).cast(), 0);
        for table in tables {
            list.SetComputeRootDescriptorTable(1, table);
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        if !barriers.is_empty() {
            list.ResourceBarrier(&barriers);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_a_complete_unbroken_pair_can_interpolate() {
        for mask in 0..16 {
            assert_eq!(super::needs_history(mask & 1 != 0, mask & 2 != 0, mask & 4 != 0, mask & 8 != 0), mask != 7);
        }
    }

    use std::collections::{HashMap, HashSet};

    use super::*;

    #[derive(Clone, Copy, Default)]
    struct AccessState {
        dirty_write: bool,
        dirty_read: bool,
    }

    fn step_rw(step: &DispatchStep, show_b: bool) -> (Vec<UavTarget>, Vec<UavTarget>) {
        match step.pass {
            PREP => (vec![], vec![UavTarget::Dilated]),
            CLEAR => (vec![], vec![UavTarget::Keys, UavTarget::Level(0)]),
            KEYS => (vec![UavTarget::Dilated, UavTarget::Keys], vec![UavTarget::Keys]),
            SCATTER => (vec![UavTarget::Dilated, UavTarget::Keys], vec![UavTarget::Level(0)]),
            DOWN => (vec![UavTarget::Level(step.level)], vec![UavTarget::Level(step.level + 1)]),
            UP => (vec![UavTarget::Level(step.level), UavTarget::Level(step.level + 1)], vec![UavTarget::Level(step.level)]),
            DOWN2 => (
                vec![UavTarget::Level(step.level)],
                vec![UavTarget::Level(step.level + 1), UavTarget::Level(step.level + 2)],
            ),
            UP2 => (
                vec![UavTarget::Level(step.level), UavTarget::Level(step.level + 1), UavTarget::Level(step.level + 2)],
                vec![UavTarget::Level(step.level)],
            ),
            RESOLVE => {
                let k = step.frame_index.expect("RESOLVE must carry frame_index");
                let reads = if show_b { vec![] } else { vec![UavTarget::Keys, UavTarget::Level(0)] };
                (reads, vec![UavTarget::Output(k)])
            }
            other => panic!("unexpected pass {other} in generate plan"),
        }
    }

    fn simulate_generate_frames_mode(frames: &[(bool, usize)], fast: bool) {
        let mut state: HashMap<UavTarget, AccessState> = HashMap::new();
        for &(show_b, count) in frames {
            let mut steps = Vec::new();
            for_each_generate_step_mode(show_b, count, fast, |step| steps.push(step));

            for step in &steps {
                let mut unique_pre = HashSet::new();
                for &target in &step.pre_barriers {
                    assert!(unique_pre.insert(target), "duplicate pre-barrier for {target:?} in pass {}", step.pass);
                    state.insert(target, AccessState::default());
                }

                let (reads, writes) = step_rw(step, show_b);
                for &r in &reads {
                    let s = state.get(&r).copied().unwrap_or_default();
                    assert!(!s.dirty_write, "RAW hazard on {r:?} at pass {} (level={}, k={:?})", step.pass, step.level, step.frame_index);
                }
                for &w in &writes {
                    let s = state.get(&w).copied().unwrap_or_default();
                    assert!(!s.dirty_write, "WAW hazard on {w:?} at pass {} (level={}, k={:?})", step.pass, step.level, step.frame_index);
                    assert!(!s.dirty_read, "WAR hazard on {w:?} at pass {} (level={}, k={:?})", step.pass, step.level, step.frame_index);
                }
                for r in reads {
                    state.entry(r).or_default().dirty_read = true;
                }
                for w in writes {
                    state.entry(w).or_default().dirty_write = true;
                }

                let mut unique_post = HashSet::new();
                for &target in &step.post_barriers {
                    assert!(unique_post.insert(target), "duplicate post-barrier for {target:?} in pass {}", step.pass);
                    state.insert(target, AccessState::default());
                }
            }

            // Outputs, keys, and level 0 (when !show_b) must be clean after the frame finishes.
            for k in 0..count {
                let s = state.get(&UavTarget::Output(k)).copied().unwrap_or_default();
                assert!(!s.dirty_write && !s.dirty_read, "Output({k}) left dirty after generate");
            }
            if !show_b {
                for target in [UavTarget::Keys, UavTarget::Level(0)] {
                    let s = state.get(&target).copied().unwrap_or_default();
                    assert!(!s.dirty_write && !s.dirty_read, "{target:?} left dirty after !show_b generate");
                }
            }
        }
    }

    #[test]
    fn mvfg_targeted_barriers_close_all_intra_and_cross_frame_hazards() {
        for fast in [false, true] {
            // count == 1: !show_b and show_b
            simulate_generate_frames_mode(&[(false, 1), (false, 1)], fast);
            simulate_generate_frames_mode(&[(true, 1), (true, 1)], fast);
            // count > 1: !show_b across multiple frames and across a show_b reset
            simulate_generate_frames_mode(&[(false, 3), (false, 3)], fast);
            simulate_generate_frames_mode(&[(false, 3), (true, 3), (false, 3)], fast);
            simulate_generate_frames_mode(&[(false, MOST as usize), (false, MOST as usize)], fast);
        }
    }

    #[test]
    fn fast_mvfg_setting_parses() {
        assert!(parse_fast_mvfg(None));
        assert!(parse_fast_mvfg(Some("1")));
        assert!(parse_fast_mvfg(Some("true")));
        assert!(!parse_fast_mvfg(Some("0")));
        assert!(!parse_fast_mvfg(Some("off")));
        assert!(!parse_fast_mvfg(Some("FALSE")));
        assert!(!parse_fast_mvfg(Some("no")));
    }

    #[test]
    fn mvfg_barrier_plan_matches_per_pass_contract() {
        // show_b == true, count == 1: only RESOLVE with Output(0) barrier.
        let mut steps_show_b = Vec::new();
        for_each_generate_step(true, 1, |s| steps_show_b.push(s));
        assert_eq!(steps_show_b.len(), 1);
        assert_eq!(steps_show_b[0].pass, RESOLVE);
        assert!(steps_show_b[0].pre_barriers.is_empty());
        assert_eq!(steps_show_b[0].post_barriers.as_slice(), &[UavTarget::Output(0)]);

        // show_b == false, count == 3: verify PREP, CLEAR, KEYS, SCATTER, DOWN, UP, and every RESOLVE.
        let mut steps = Vec::new();
        for_each_generate_step(false, 3, |s| steps.push(s));

        assert_eq!(steps[0].pass, PREP);
        assert_eq!(steps[0].pre_barriers.as_slice(), &[UavTarget::Dilated]);
        assert_eq!(steps[0].post_barriers.as_slice(), &[UavTarget::Dilated]);

        let clears: Vec<_> = steps.iter().filter(|s| s.pass == CLEAR).collect();
        assert_eq!(clears.len(), 3);
        for s in clears {
            assert_eq!(s.post_barriers.as_slice(), &[UavTarget::Keys, UavTarget::Level(0)]);
        }

        let keys: Vec<_> = steps.iter().filter(|s| s.pass == KEYS).collect();
        assert_eq!(keys.len(), 3);
        for s in keys {
            assert_eq!(s.post_barriers.as_slice(), &[UavTarget::Keys]);
        }

        let scatters: Vec<_> = steps.iter().filter(|s| s.pass == SCATTER).collect();
        assert_eq!(scatters.len(), 3);
        for s in scatters {
            assert_eq!(s.post_barriers.as_slice(), &[UavTarget::Level(0)]);
        }

        let downs: Vec<_> = steps.iter().filter(|s| s.pass == DOWN).collect();
        assert_eq!(downs.len(), 3 * LEVELS);
        let expected_down_pre: Vec<_> = (1..=LEVELS).map(UavTarget::Level).collect();
        for s in downs {
            if s.level == 0 {
                assert_eq!(s.pre_barriers.as_slice(), expected_down_pre.as_slice());
            } else {
                assert!(s.pre_barriers.is_empty());
            }
            assert_eq!(s.post_barriers.as_slice(), &[UavTarget::Level(s.level + 1)]);
        }

        let ups: Vec<_> = steps.iter().filter(|s| s.pass == UP).collect();
        assert_eq!(ups.len(), 3 * LEVELS);
        let expected_up_pre: Vec<_> = (0..LEVELS).map(UavTarget::Level).collect();
        for s in ups {
            if s.level == LEVELS - 1 {
                assert_eq!(s.pre_barriers.as_slice(), expected_up_pre.as_slice());
            } else {
                assert!(s.pre_barriers.is_empty());
            }
            assert_eq!(s.post_barriers.as_slice(), &[UavTarget::Level(s.level)]);
        }

        let resolves: Vec<_> = steps.iter().filter(|s| s.pass == RESOLVE).collect();
        assert_eq!(resolves.len(), 3);
        for (k, s) in resolves.iter().enumerate() {
            assert_eq!(
                s.post_barriers.as_slice(),
                &[UavTarget::Output(k), UavTarget::Keys, UavTarget::Level(0)],
                "every !show_b RESOLVE (including k == count - 1) must barrier Output(k), Keys, and Level(0)"
            );
        }

        // interface covers every output 0..count.
        for count in [1usize, 3, MOST as usize] {
            let targets: Vec<_> = interface_barrier_outputs(count).collect();
            let expected: Vec<_> = (0..count).collect();
            assert_eq!(targets, expected);
        }
    }

    #[test]
    fn mvfg_all_eight_passes_compile_with_d3dcompile() {
        for pass in 0..PASSES {
            let source = format!("#define PASS {pass}\n{SOURCE}");
            let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .unwrap_or_else(|e| panic!("mvfg.hlsl PASS {pass} failed to compile: {e}"));
            assert!(!code.is_empty(), "mvfg.hlsl PASS {pass} produced empty bytecode");
        }
        for (label, defines) in [
            ("fast pass 0", "#define PASS 0\n#define MVFG_FAST 1\n"),
            ("fast pass 1", "#define PASS 1\n#define MVFG_FAST 1\n"),
            ("fast pass 2", "#define PASS 2\n#define MVFG_FAST 1\n"),
            ("fast pass 3", "#define PASS 3\n#define MVFG_FAST 1\n"),
            ("fast pass 6 SDR", "#define PASS 6\n#define MVFG_FAST 1\n#define MVFG_HDR 0\n"),
            ("fast pass 6 HDR", "#define PASS 6\n#define MVFG_FAST 1\n#define MVFG_HDR 1\n"),
            ("fast pass 7 SDR", "#define PASS 7\n#define MVFG_FAST 1\n#define MVFG_HDR 0\n"),
            ("fast pass 7 HDR", "#define PASS 7\n#define MVFG_FAST 1\n#define MVFG_HDR 1\n"),
            ("fast pass 8 DOWN2", "#define PASS 8\n#define MVFG_FAST 1\n"),
            ("fast pass 9 UP2", "#define PASS 9\n#define MVFG_FAST 1\n"),
        ] {
            let source = format!("{defines}{SOURCE}");
            let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .unwrap_or_else(|e| panic!("mvfg.hlsl {label} failed to compile: {e}"));
            assert!(!code.is_empty(), "mvfg.hlsl {label} produced empty bytecode");
        }
    }

    #[test]
    fn near_edge_reverse_z_threshold_matches_meters() {
        fn meters_ref(rz: f32, nearp: f32, farp: f32) -> f32 {
            let n = nearp.min(farp);
            let f = nearp.max(farp);
            let far_inf = n / rz.max(1e-9);
            let finite = n * f / (n + rz.max(0.0) * (f - n));
            if rz <= 0.0 { 1e5 } else if f > 1e6 || f <= n { far_inf } else { finite }
        }
        for &(nearp, farp) in &[(0.15_f32, 10000.0_f32), (10000.0, 0.15), (0.1, 1e9), (0.1, 0.1)] {
            let n = nearp.min(farp);
            let f = nearp.max(farp);
            let is_inf = f > 1e6 || f <= n;
            for &zp in &[0.05_f32, 0.2, 1.0, 5.0, 25.0, 200.0, 5000.0, 1e5] {
                let z_thresh = zp * 0.8 - 0.1;
                let rz_cut = if z_thresh > 0.0 && z_thresh <= 1e5 {
                    let raw = if is_inf { n / z_thresh } else { (n * f / z_thresh - n) / (f - n) };
                    raw.max(0.0)
                } else {
                    f32::INFINITY
                };
                for &rz in &[0.0_f32, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.2, 0.5, 0.9, 1.0] {
                    let ref_hit = meters_ref(rz, nearp, farp) < z_thresh;
                    let fast_hit = z_thresh > 0.0 && rz > rz_cut;
                    // Ignore exact boundary ties within 1e-5 relative tolerance due to fp32 rounding.
                    let m = meters_ref(rz, nearp, farp);
                    if (m - z_thresh).abs() > z_thresh.abs() * 1e-5 + 1e-5 {
                        assert_eq!(
                            fast_hit, ref_hit,
                            "mismatch for nearp={nearp} farp={farp} zp={zp} rz={rz} m={m} z_thresh={z_thresh} rz_cut={rz_cut}"
                        );
                    }
                }
            }
        }
    }
}
