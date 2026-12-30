//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, through NVIDIA Streamline
//! ([`crate::streamline`]), or AMD's FSR frame generation
//! ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one, two or three: 2x to 4x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to three, FSR one); off until
//! asked. Unless one is named, DLSS generates where Streamline is loaded
//! and offers it, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! The two differ in who shows the frames. With DLSS, Streamline does: the
//! swap chain is its proxy, a frame's camera and inputs are given to it
//! ([`streamline_frame`]) and the title's present, made as it always is,
//! becomes the generated frames and the title's own, each shown at its time
//! by Streamline's pacing. With FSR the layer does: the context is made and
//! driven through AMD's runtime ([`crate::ffx`]), it writes into pictures of
//! ours, and a thread of ours shows them (below). Both need the same three
//! things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! With FSR, at a present the frames between the last picture and this one
//! are generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! An early next present waits for the kept picture before reusing its textures.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - FSR on: the presenting side ([`Presenting`]) is made there and the
//!   pacer started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the context is
//!   made at the first frame with inputs;
//! - FSR off: what waits of the last frame is caught up with, our lists are
//!   retired as their fences complete, and the presenting side, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - DLSS on, off, or from one count to another: Streamline is given the
//!   new options ([`crate::streamline::dlssg`]). Only temporary pauses,
//!   re-arms and resizes keep resources while off;
//! - from one generator to the other: the one before goes off first, then
//!   the other comes on as above; the generation starts anew.
//!
//! FSR given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why. A context AMD's runtime refuses to make is not
//! asked of it again for the same picture, render size and flags; FSR
//! steps aside meanwhile, and DLSS does not take over.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_DEVICE_REMOVED, IDXGISwapChain3};
use windows::core::Interface;

use crate::host::{
    HITCH_FG_LOCK, HITCH_FG_PACER_PRESENT, HITCH_FG_PRESENT, HITCH_FG_SUBMIT, Host, HostList,
    time_hitch, transition,
};
use crate::object::This;

mod live;
pub use live::{Backend, Blocked, Cap, DlssStack, Live, live};
pub(crate) use live::OBSERVED;
use live::Refusal;

/// The most frames generated to one of the title's (a 4x rate).
const MOST_GENERATED: u32 = 3;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the ping-pong kept frames and the generated ones) are in
/// between the lists that use them: copy source, pixel shader read, and compute SRV read
/// (all D3D12 read bits, so MVFG reads `kept[prev]` and `kept[cur]` with zero barriers).
const PICTURE_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through Streamline ([`crate::streamline`]), which also
    /// shows the frames.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]),
    /// on any card, up to 4x.
    Mvfg,
}

impl Generator {
    const BOTH: [Generator; 3] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 XeSS,
/// 4 MVFG, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// Settings are loaded before the gameplay device is created. Only Auto
/// and DLSS can use Streamline for the initial frame generation request.
pub(crate) fn dlss_asked_at_start() -> bool {
    ASKED.load(Relaxed) != 0 && matches!(ASKED_GENERATOR.load(Relaxed), 0 | 1)
}

/// [`prepare`]'s findings by generator: the most frames it generates to one
/// of the title's, or why it is not there.
static OFFERED: [OnceLock<Result<u32, Refusal>>; 3] = [const { OnceLock::new() }; 3];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    OFFERED[generator.index()]
        .get()
        .map_or_else(|| Err(NO_UPSCALER.to_owned()), |found| found.clone().map_err(|refusal| refusal.why))
        .map(|most| most_now(generator, most))
}

/// The most frames DLSS generates to one of the title's, the highest
/// Streamline has said with its frame generation on (0: not said yet).
/// [`prepare`] asks before the swap chain is made, when Streamline may not
/// know. Only ever raised ([`raise_most`]), while an explicit driver step-down
/// cap (`streamline::stepped_down_max`) acts as a hard ceiling.
static DLSS_MOST: AtomicU32 = AtomicU32::new(0);

/// [`DLSS_MOST`] was said with frames generated, so it is the card's answer
/// and not the 1 Streamline can say before it has started.
static DLSS_MOST_SETTLED: AtomicBool = AtomicBool::new(false);

/// Takes `most`, a count Streamline just said, into `known` only where it
/// is more: a transient 1 (or 0) on resume or on a first poll never lowers
/// a 4x it said before.
fn raise_most(known: &AtomicU32, most: u32) {
    known.fetch_max(most, Relaxed);
}

/// `offered`, what [`prepare`] found for `generator`, or for DLSS what
/// Streamline has said since (capped only if Streamline explicitly stepped down).
fn most_now(generator: Generator, offered: u32) -> u32 {
    let base = most_for(generator, offered, DLSS_MOST.load(Relaxed));
    match (generator, crate::streamline::stepped_down_max()) {
        (Generator::Dlss, Some(cap)) => base.min(cap),
        _ => base,
    }
}

/// For DLSS the more of `offered` and `said` (what Streamline has said,
/// 0 not yet), held to [`MOST_GENERATED`]: a later lower report never takes
/// back an offered multiplier. For FSR `offered`.
fn most_for(generator: Generator, offered: u32, said: u32) -> u32 {
    match generator {
        Generator::Dlss => offered.max(said).min(MOST_GENERATED),
        Generator::Fsr | Generator::Mvfg => offered,
    }
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        4 => Generator::Mvfg,
        _ => default_generator(),
    }
}

/// The generator Auto would choose, even while a specific one is requested.
pub fn default_generator() -> Generator {
    if !can(Generator::Dlss) && can(Generator::Fsr) { Generator::Fsr } else { Generator::Dlss }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, no Streamline, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 XeSS, 4 MVFG; `None`: the default,
/// DLSS where it can generate, else FSR), from any thread at any time; taken
/// at the title's next present (XeSS is picked up at startup by [`crate::xefg`]).
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=4)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// Multiplier (`2..=4`) requested via `settings.ini` when `frame_generator = xess`
/// (`3`) and `frame_generation` is non-zero (`1..=3` generated frames), else `0`.
pub(crate) fn asked_xess_multiplier() -> u32 {
    if ASKED_GENERATOR.load(Relaxed) != 3 {
        return 0;
    }
    let generated = ASKED.load(Relaxed);
    if (1..=3).contains(&generated) { generated + 1 } else { 0 }
}

/// XeSS presents in this run. The swap chain settles that when it is made.
pub fn xess_presents() -> bool {
    crate::xefg::presents()
}

/// XeSS is the generator asked for, whether or not it could start.
pub fn xess_asked() -> bool {
    ASKED_GENERATOR.load(Relaxed) == 3
}

fn unavailable_status(why: &str) -> String {
    if let Some(reason) = why
        .strip_prefix("DLSS: ")
        .and_then(|s| s.strip_prefix(crate::streamline::SUPPORT_RESULT))
    {
        return format!("DLSS error {reason}.");
    }
    format!("Not there: {why}.")
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    if crate::xefg::presents() {
        let cap_note = match crate::xefg::capped() {
            Some((req, cap)) => format!(" ({req}x requested; Intel caps XeSS FG at {cap}x on non-Intel GPUs — 3x/4x require Intel Arc)"),
            None => String::new(),
        };
        return match crate::xefg::status() {
            Some((version, shown)) => {
                format!("Intel XeSS {version} {shown}x generates (chosen at startup){cap_note}; these entries count in a run without it.")
            }
            None => format!("Intel XeSS frame generation is on (chosen at startup){cap_note}, waiting for the upscaler's frames; these entries count in a run without it."),
        };
    }
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if ASKED_GENERATOR.load(Relaxed) == 3 {
        return "XeSS frame generation is unavailable. Enable it at startup with libxess_fg.dll and libxell.dll installed.".to_owned();
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return unavailable_status(&why),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return "Paused: native mode supplies no FG inputs. Select FSR, XeSS or DLSS.".to_owned();
    }
    let count = asked.min(most);
    let active = (running(), generated_each()) == (Some(generator), count);
    if generator == Generator::Dlss {
        return dlss_status(asked, most, active.then(|| SL_PRESENTS.load(Relaxed)));
    }
    let mut said = if active {
        let version = if generator == Generator::Fsr { format!(" {}", fsr_version()) } else { String::new() };
        format!("{}{version} set to {}x. Last group: {} extra Present(s) accepted.", generator.name(), count + 1, observed_each())
    } else {
        format!("{}: taken at the title's next present.", generator.name())
    };
    if asked > most {
        said.push_str(&format!(" Its most is {}x.", most + 1));
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
pub(crate) fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
/// For XeSS, 0 (FSR's, which turns the layer's generation off): that is
/// Intel's swap chain (`crate::xefg`), taken at startup, and the layer's
/// own generators never stand in for it.
fn wanted() -> (Generator, u32) {
    with_inputs(requested(), crate::dlss::on())
}

fn with_inputs(request: (Generator, u32), upscaling: bool) -> (Generator, u32) {
    if !upscaling && matches!(request.0, Generator::Mvfg | Generator::Fsr) {
        (request.0, 0)
    } else {
        request
    }
}

fn requested() -> (Generator, u32) {
    if ASKED_GENERATOR.load(Relaxed) == 3 {
        return (Generator::Fsr, 0);
    }
    let generator = chosen();
    match OFFERED[generator.index()].get() {
        Some(Ok(most)) if can(generator) => (generator, asked().min(most_now(generator, *most))),
        _ => (generator, 0),
    }
}

/// Whether DLSS Frame Generation through Streamline is currently requested.
pub(crate) fn dlss_wanted() -> bool {
    dlss_wanted_count() != 0
}

/// Whether a layer-paced generator (FSR or MVFG) is asked for and can run,
/// also before the present that starts it.
pub(crate) fn own_wanted() -> bool {
    matches!(selected(wanted()), Some(Generator::Fsr | Generator::Mvfg))
}

/// Requested DLSS frames per real frame, limited to what the runtime offers.
pub(crate) fn dlss_wanted_count() -> u32 {
    if crate::xefg::on() {
        return 0;
    }
    match wanted() {
        (Generator::Dlss, count) => count,
        (Generator::Fsr | Generator::Mvfg, _) => 0,
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off). A stopped side
/// can still own in-flight submissions.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

// GENERATED_EACH is the configured count, published before creation can
// fail. Publish headroom only after FSR generation or a healthy DLSS-G status.
static RESERVED_EACH: AtomicU32 = AtomicU32::new(0);

pub(crate) fn reserved_generated_each() -> u32 {
    RESERVED_EACH.load(Relaxed)
}

/// True when the active or configured frame generator is the layer's own
/// lightweight MVFG compute pipeline whose buffers live inside tracked
/// `hostmem` pools (`Pool::FrameGen`), with no hidden external SDK VRAM.
pub(crate) fn mvfg_only() -> bool {
    if crate::xefg::on() {
        return false;
    }
    match running() {
        Some(Generator::Mvfg) => true,
        Some(Generator::Dlss | Generator::Fsr) => false,
        None => chosen() == Generator::Mvfg && asked() > 0,
    }
}

/// Generated-frames count for external SDK generators (DLSS-G / FSR-FG) that
/// hold uncounted internal runtime VRAM outside `hostmem` pools.
pub(crate) fn external_sdk_generated_each() -> u32 {
    if mvfg_only() { 0 } else { generated_each() }
}

/// Reserved generated-frames count for external SDK generators (DLSS-G / FSR-FG).
pub(crate) fn external_sdk_reserved_generated_each() -> u32 {
    if mvfg_only() { 0 } else { reserved_generated_each() }
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::BOTH.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

/// Whether a layer-managed generator (DLSS or FSR) is currently running or
/// actually available to run (including across temporary pauses). Blocked or
/// restart-pending requests, or requests while the layer upscaler is off,
/// return `false` so native pacing stays eligible.
pub(crate) fn generator_effective() -> bool {
    running().is_some() || (wanted().1 != 0 && crate::dlss::on())
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// What a dispatch of the title's reads besides its description, taken as the
/// title makes the call, for one that is recorded later on another thread
/// (`crate::list::defer_rr_evaluate`).
#[derive(Clone, Copy)]
pub(crate) struct TitleFrameInputs {
    camera: Option<Camera>,
    consumed: crate::framewarp::ConsumedInput,
}

thread_local! {
    static TITLE_FRAME_INPUTS: std::cell::Cell<Option<TitleFrameInputs>> = const { std::cell::Cell::new(None) };
}

impl TitleFrameInputs {
    pub(crate) fn capture() -> Self {
        Self { camera: title_camera(), consumed: consumed_input() }
    }

    /// Runs `run` with these in place of what the title has now.
    pub(crate) fn replay<T>(self, run: impl FnOnce() -> T) -> T {
        let before = TITLE_FRAME_INPUTS.replace(Some(self));
        let result = run();
        TITLE_FRAME_INPUTS.set(before);
        result
    }
}

/// The title's camera, on the thread that records its upscaler dispatch: the source selects a
/// viewport using TLS.
pub(crate) fn title_camera() -> Option<Camera> {
    match TITLE_FRAME_INPUTS.get() {
        Some(inputs) => inputs.camera,
        None => CAMERA_SOURCE.get().and_then(|read| read()),
    }
}

fn consumed_input() -> crate::framewarp::ConsumedInput {
    TITLE_FRAME_INPUTS.get().map_or_else(crate::framewarp::snapshot_consumed, |inputs| inputs.consumed)
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: Streamline, set up when the host device was made, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::BOTH {
        let found = OFFERED[generator.index()]
            .get_or_init(|| match generator {
                Generator::Dlss => available_dlss(),
                Generator::Fsr => available_fsr(),
                Generator::Mvfg => available_mvfg(),
            })
            .clone();
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(refusal) => format!("frame generation by {name} not there: {}", refusal.why),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames DLSS generates to one of the title's, or why it is not
/// there: Streamline with its frame generation, which it loads only on a
/// card and driver that support it.
fn available_dlss() -> Result<u32, Refusal> {
    if !crate::streamline::active() {
        let why = crate::streamline::status().unwrap_or_else(|| "Streamline is not set up".to_owned());
        return Err(Refusal { blocked: live::dlss_blocked(), why });
    }
    if CAMERA_SOURCE.get().is_none() {
        return Err(Refusal { blocked: Blocked::GameBuild, why: NO_CAMERA_HOOK.to_owned() });
    }
    // The MFG Unlocker generates up to 4x whatever Streamline reports (#198).
    if crate::streamline::mfg_unlocker_loaded() {
        return Ok(MOST_GENERATED);
    }
    // One until Streamline says more ([`DLSS_MOST`]).
    Ok(crate::streamline::dlssg_state().map_or(1, |(_, _, most)| most.clamp(1, MOST_GENERATED)))
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
fn available_fsr() -> Result<u32, Refusal> {
    crate::ffx::prepare().map_err(|why| Refusal {
        blocked: Blocked::NotInstalled,
        why: format!("AMD's FidelityFX runtime is not there: {why}"),
    })?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(Refusal { blocked: Blocked::GameBuild, why: NO_CAMERA_HOOK.to_owned() });
    }
    let versions: Vec<String> = crate::ffx::versions(crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err(Refusal {
            blocked: Blocked::Unsupported("FSR frame generation is not supported on this GPU."),
            why: "AMD's FidelityFX runtime offers no frame generation on this card".to_owned(),
        });
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames MVFG generates to one of the title's (held to what the
/// layer's pacing here takes, [`MOST_GENERATED`]), or why it is not there:
/// it needs only the title's camera.
fn available_mvfg() -> Result<u32, Refusal> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(Refusal { blocked: Blocked::GameBuild, why: NO_CAMERA_HOOK.to_owned() });
    }
    Ok(crate::mvfg::MOST.min(MOST_GENERATED))
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    made_for: [D3D12_RESOURCE_DESC; 2],
    /// When a frame last took the pair (`crate::host::note_used`).
    used: AtomicU64,
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    /// The title's reset, where a cut is not ruled out ([`kept_reset`]).
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
    consumed: crate::framewarp::ConsumedInput,
    // An NR activation and its dispatch. Zero means NR was inactive.
    serial: u64,
    nr_epoch: u64,
}

/// A slot with no references outside the pool is safe to write again.
/// Sized with headroom for record-ahead lists, submitted inputs, and pacer/SL holds.
const COPY_SLOTS: usize = 12;
/// A pair no frame took for this long and this many frames is let go.
const COPY_IDLE_MS: u64 = 10_000;
const COPY_IDLE_FRAMES: u64 = 300;
static COPIES: Mutex<Vec<Arc<InputCopies>>> = Mutex::new(Vec::new());

pub(crate) fn input_counts() -> Option<[usize; 2]> {
    let pool = COPIES.try_lock().ok()?;
    let idle = pool.iter().filter(|pair| Arc::strong_count(pair) == 1).count();
    Some([idle, pool.len() - idle])
}

#[derive(Debug, PartialEq, Eq)]
enum CopySlot {
    Reuse(usize),
    Replace(usize),
    New,
}

fn copy_slot<T>(pool: &[Arc<T>], fits: impl Fn(&T) -> bool) -> Option<CopySlot> {
    let mut idle = None;
    for (index, copies) in pool.iter().enumerate() {
        if Arc::strong_count(copies) == 1 {
            if fits(copies) {
                return Some(CopySlot::Reuse(index));
            }
            idle = Some(index);
        }
    }
    idle.map(CopySlot::Replace).or_else(|| (pool.len() < COPY_SLOTS).then_some(CopySlot::New))
}

/// Takes the idle pairs that are `old` out of the pool: those a burst added
/// and those of a render size no longer used.
fn take_old<T>(pool: &mut Vec<Arc<T>>, old: impl Fn(&T) -> bool) -> smallvec::SmallVec<[Arc<T>; COPY_SLOTS]> {
    pool.extract_if(.., |copies| Arc::strong_count(copies) == 1 && old(copies)).collect()
}

/// Inputs by title list until submission, or `None` if the upscale or
/// the input copy failed.
static PENDING: Mutex<Vec<(usize, Option<Inputs>)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

// Deferred retirement and capture epochs adapted from @fantastic-candy, #2918.
// PENDING serializes queue changes and pose publication, in that order.
// COPIES never nests with PENDING. A recorder may outlive a generator switch.
static INPUT_EPOCH: AtomicU64 = AtomicU64::new(0);
static CAPTURE_DIRTY: AtomicBool = AtomicBool::new(false);
static TRIM: AtomicBool = AtomicBool::new(false);

fn current_inputs<'a, T>(lock: &'a Mutex<T>, epoch: &AtomicU64, captured: u64) -> Option<MutexGuard<'a, T>> {
    let guard = held(lock);
    (epoch.load(Acquire) == captured).then_some(guard)
}

/// The last submitted dispatch, until present. Some(None) is an explicit
/// miss: a recovery before that same present cannot reuse pre-miss history.
static SUBMITTED: Mutex<Option<Option<Inputs>>> = Mutex::new(None);

fn take_submitted() -> Option<Inputs> {
    let submitted = held(&SUBMITTED).take();
    if matches!(submitted, Some(None)) && crate::framewarp::active() {
        crate::framewarp::missed_present();
    }
    submitted.flatten()
}

/// `None` means no earlier dispatch. A failed copy, like an explicit cut,
/// breaks continuity even if a later dispatch supplies usable resources.
fn carry_reset<T>(
    previous: Option<&mut Option<T>>,
    next: &mut Option<T>,
    reset: impl Fn(&mut T) -> &mut bool,
) {
    if let (Some(prior), Some(input)) = (previous, next) {
        *reset(input) |= prior.as_mut().is_none_or(|earlier| *reset(earlier));
    }
}

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static GENERATED_PRESENTED: AtomicU64 = AtomicU64::new(0);
static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static STATUS: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static CANCELED: AtomicU64 = AtomicU64::new(0);
static UNDELIVERED: AtomicU64 = AtomicU64::new(0);
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: AtomicU64 = AtomicU64::new(0);
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

// Lightweight 5-second release pacing telemetry (independent of diagnostics `report()`).
static NATIVE_PAUSED: AtomicU64 = AtomicU64::new(0);
static SKIP_PLAIN: AtomicU64 = AtomicU64::new(0);
static SKIP_STEP: AtomicU64 = AtomicU64::new(0);
static SKIP_INPUTS: AtomicU64 = AtomicU64::new(0);
static SKIP_CAMERA: AtomicU64 = AtomicU64::new(0);
static SKIP_FAILED: AtomicU64 = AtomicU64::new(0);
static HISTORY_ONLY: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static GAP_BINS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static GPU_GAP_BINS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static PRESENT_EXEC_US: AtomicU64 = AtomicU64::new(0);
static PRESENT_EXEC_N: AtomicU64 = AtomicU64::new(0);
static PRESENT_EXEC_MAX_US: AtomicU64 = AtomicU64::new(0);

fn note_present_exec_us(us: u64) {
    PRESENT_EXEC_US.fetch_add(us, Relaxed);
    PRESENT_EXEC_N.fetch_add(1, Relaxed);
    PRESENT_EXEC_MAX_US.fetch_max(us, Relaxed);
}

fn gap_bin(us: u128) -> usize {
    [4_000, 12_000, 24_000, 36_000, 50_000].partition_point(|&limit| limit <= us)
}

pub(crate) fn observed_each() -> u32 {
    match (running(), OBSERVED.get()) {
        (Some(Generator::Dlss), _) => generated_each(),
        (Some(Generator::Mvfg), Some((Backend::Mvfg, n)))
        | (Some(Generator::Fsr), Some((Backend::Fsr, n))) => n.saturating_sub(1),
        _ => 0,
    }
}

static PACING_TITLE: AtomicU64 = AtomicU64::new(0);
static PACING_GEN_SHOWN: AtomicU64 = AtomicU64::new(0);
static PACING_DROPPED_PERMIT: AtomicU64 = AtomicU64::new(0);
static PACING_DROPPED_CATCHUP: AtomicU64 = AtomicU64::new(0);
static PACING_LATE: AtomicU64 = AtomicU64::new(0);
static PACING_RESETS: AtomicU64 = AtomicU64::new(0);
static PACING_TURN_RESETS: AtomicU64 = AtomicU64::new(0);
static PACING_TITLE_PRES_US: AtomicU64 = AtomicU64::new(0);
static PACING_TITLE_PRES_N: AtomicU64 = AtomicU64::new(0);
static PACING_TITLE_PRES_MAX_US: AtomicU64 = AtomicU64::new(0);
static PACING_PACER_PRES_US: AtomicU64 = AtomicU64::new(0);
static PACING_PACER_PRES_N: AtomicU64 = AtomicU64::new(0);
static PACING_PACER_PRES_MAX_US: AtomicU64 = AtomicU64::new(0);
static PACING_GPU_PACE_US: AtomicU64 = AtomicU64::new(0);
static PACING_GPU_PACE_N: AtomicU64 = AtomicU64::new(0);
static PACING_GPU_PACE_MAX_US: AtomicU64 = AtomicU64::new(0);
static PACING_INTERVAL_US: AtomicU64 = AtomicU64::new(0);

fn note_present_us(on_pacer: bool, us: u64) {
    if on_pacer {
        PACING_PACER_PRES_US.fetch_add(us, Relaxed);
        PACING_PACER_PRES_N.fetch_add(1, Relaxed);
        PACING_PACER_PRES_MAX_US.fetch_max(us, Relaxed);
    } else {
        PACING_TITLE_PRES_US.fetch_add(us, Relaxed);
        PACING_TITLE_PRES_N.fetch_add(1, Relaxed);
        PACING_TITLE_PRES_MAX_US.fetch_max(us, Relaxed);
    }
}

/// Logs a lightweight 5-second pacing summary in release and diagnostics builds
/// while FSR or MVFG frame generation is active.
pub(crate) fn pacing_line() {
    // Independent of the optional diagnostics report, including while the owner is off.
    let native_paused = NATIVE_PAUSED.swap(0, Relaxed);
    let plain = SKIP_PLAIN.swap(0, Relaxed);
    let cadence = SKIP_STEP.swap(0, Relaxed);
    let no_inputs = SKIP_INPUTS.swap(0, Relaxed);
    let no_camera = SKIP_CAMERA.swap(0, Relaxed);
    let failed = SKIP_FAILED.swap(0, Relaxed);
    let history_only = HISTORY_ONLY.swap(0, Relaxed);
    let rejected = REJECTED.swap(0, Relaxed);
    let gaps = GAP_BINS.each_ref().map(|n| n.swap(0, Relaxed));
    let gpu_gaps = GPU_GAP_BINS.each_ref().map(|n| n.swap(0, Relaxed));
    let pres_exec_us = PRESENT_EXEC_US.swap(0, Relaxed);
    let pres_exec_n = PRESENT_EXEC_N.swap(0, Relaxed);
    let pres_exec_max_us = PRESENT_EXEC_MAX_US.swap(0, Relaxed);
    let avg_ms = |sum_us: u64, n: u64| if n > 0 { sum_us as f64 / 1e3 / n as f64 } else { 0.0 };
    if native_paused | plain | cadence | no_inputs | no_camera | failed | history_only | rejected != 0
        || gaps.iter().any(|&n| n != 0)
        || gpu_gaps.iter().any(|&n| n != 0)
    {
        tracing::info!(
            native_paused,
            plain,
            cadence,
            no_inputs,
            no_camera,
            failed,
            history_only,
            rejected,
            gap_bins = ?gaps,
            gpu_gap_bins = ?gpu_gaps,
            present_exec_ms = format_args!("{:.2}", avg_ms(pres_exec_us, pres_exec_n)),
            present_exec_max_ms = format_args!("{:.1}", pres_exec_max_us as f64 / 1e3),
            "frame generation outcomes (5s) Present return gaps ms [0,4,12,24,36,50+]"
        );
    }
    let title = PACING_TITLE.swap(0, Relaxed);
    let gen_shown = PACING_GEN_SHOWN.swap(0, Relaxed);
    let dropped_permit = PACING_DROPPED_PERMIT.swap(0, Relaxed);
    let dropped_catchup = PACING_DROPPED_CATCHUP.swap(0, Relaxed);
    let late = PACING_LATE.swap(0, Relaxed);
    let resets = PACING_RESETS.swap(0, Relaxed);
    let turn_resets = PACING_TURN_RESETS.swap(0, Relaxed);
    let title_pres_us = PACING_TITLE_PRES_US.swap(0, Relaxed);
    let title_pres_n = PACING_TITLE_PRES_N.swap(0, Relaxed);
    let title_pres_max_us = PACING_TITLE_PRES_MAX_US.swap(0, Relaxed);
    let pacer_pres_us = PACING_PACER_PRES_US.swap(0, Relaxed);
    let pacer_pres_n = PACING_PACER_PRES_N.swap(0, Relaxed);
    let pacer_pres_max_us = PACING_PACER_PRES_MAX_US.swap(0, Relaxed);
    let gpu_pace_us = PACING_GPU_PACE_US.swap(0, Relaxed);
    let gpu_pace_n = PACING_GPU_PACE_N.swap(0, Relaxed);
    let gpu_pace_max_us = PACING_GPU_PACE_MAX_US.swap(0, Relaxed);
    let interval_us = PACING_INTERVAL_US.load(Relaxed);
    if title == 0 && gen_shown == 0 && title_pres_n == 0 && pacer_pres_n == 0 {
        return;
    }
    let Some(generator) = running() else {
        return;
    };
    if !matches!(generator, Generator::Fsr | Generator::Mvfg) {
        return;
    }
    let mult = generated_each() + 1;
    let avg_ms = |sum_us: u64, n: u64| if n > 0 { sum_us as f64 / 1e3 / n as f64 } else { 0.0 };
    tracing::info!(
        generator = generator.name(),
        mult,
        title,
        gen_shown,
        dropped_permit,
        dropped_catchup,
        late,
        resets,
        turn_resets,
        interval_ms = format_args!("{:.1}", interval_us as f64 / 1e3),
        title_present_ms = format_args!("{:.2}", avg_ms(title_pres_us, title_pres_n)),
        title_present_max_ms = format_args!("{:.1}", title_pres_max_us as f64 / 1e3),
        pacer_present_ms = format_args!("{:.2}", avg_ms(pacer_pres_us, pacer_pres_n)),
        pacer_present_max_ms = format_args!("{:.1}", pacer_pres_max_us as f64 / 1e3),
        gpu_pace_ms = format_args!("{:.2}", avg_ms(gpu_pace_us, gpu_pace_n)),
        gpu_pace_max_ms = format_args!("{:.1}", gpu_pace_max_us as f64 / 1e3),
        "frame generation pacing (5s)"
    );
}

/// Whether MVFG was asked for via env at startup (used to pre-compile its 8
/// compute passes on a background thread during loading).
pub(crate) fn mvfg_selected_at_start() -> bool {
    let (generator, count) = wanted();
    generator == Generator::Mvfg && count != 0
}

const DEFAULT_MVFG_MAX_INFLIGHT: usize = 0;

fn parse_mvfg_max_inflight(raw: Option<&str>) -> usize {
    let Some(s) = raw else {
        return DEFAULT_MVFG_MAX_INFLIGHT;
    };
    let s = s.trim().to_ascii_lowercase();
    if s.is_empty() {
        return DEFAULT_MVFG_MAX_INFLIGHT;
    }
    if matches!(s.as_str(), "0" | "off" | "false" | "no") {
        return 0;
    }
    s.parse::<usize>().map_or(DEFAULT_MVFG_MAX_INFLIGHT, |n| n.min(4))
}

/// Optional cap on prior MVFG frames in flight on the host graphics queue before
/// the next title present waits lock-free on the oldest submitted `Kept` fence.
/// Defaults to `0` (off): on 4-buffer swap chains (`LARP_SWAPCHAIN_BUFFERS=4`),
/// stalling inside `present()` after submission delays only Present while RAGE
/// prepares frame N+1, creating a 2-cycle 17/85 ms `catch_up` oscillator.
/// Set `LARP_MVFG_MAX_INFLIGHT=1..4` only for explicit A/B diagnostics.
fn mvfg_max_inflight() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let limit = parse_mvfg_max_inflight(std::env::var("LARP_MVFG_MAX_INFLIGHT").ok().as_deref());
        if limit != DEFAULT_MVFG_MAX_INFLIGHT {
            tracing::info!(max_inflight = limit, "MVFG GPU fence pacing override (LARP_MVFG_MAX_INFLIGHT)");
        }
        limit
    })
}

/// Returns the already-signaled `Kept` fence value to wait on when the number of
/// in-flight MVFG frames (`kept_fences` + any pending `waiting` kept picture)
/// exceeds `max_inflight`. Never returns an unsignaled fence.
fn excess_kept_fence(
    kept_fences: &mut std::collections::VecDeque<u64>,
    waiting_nonempty: bool,
    completed: u64,
    max_inflight: usize,
) -> Option<u64> {
    if max_inflight == 0 || completed == u64::MAX {
        return None;
    }
    while kept_fences.front().is_some_and(|&f| f <= completed) {
        kept_fences.pop_front();
    }
    let in_flight = kept_fences.len() + usize::from(waiting_nonempty);
    if in_flight <= max_inflight {
        return None;
    }
    let excess = in_flight - max_inflight;
    let idx = (excess - 1).min(kept_fences.len().checked_sub(1)?);
    Some(kept_fences[idx])
}

/// Waits for `fence >= target` without holding `PRESENTING`, bounded to 200 ms so
/// device removal or driver stalls can never deadlock the title thread.
fn wait_fence_bounded(fence: &ID3D12Fence, target: u64) -> Duration {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    struct FenceEvent(HANDLE);
    impl Drop for FenceEvent {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: owned Win32 event handle created by this thread.
                unsafe { CloseHandle(self.0) };
            }
        }
    }
    thread_local! {
        static EVENT: FenceEvent = {
            // SAFETY: null security, auto-reset, initially unsignaled, unnamed event.
            FenceEvent(unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) })
        };
    }

    // SAFETY: live D3D12 fence cloned before releasing `PRESENTING`.
    let done = unsafe { fence.GetCompletedValue() };
    if done >= target || done == u64::MAX {
        return Duration::ZERO;
    }
    let started = Instant::now();
    EVENT.with(|ev| {
        if ev.0.is_null() {
            return;
        }
        // SAFETY: `fence` is live and `ev.0` is a valid Win32 event handle.
        let ok = unsafe {
            fence.SetEventOnCompletion(target, windows::Win32::Foundation::HANDLE(ev.0))
        };
        if ok.is_ok() {
            // SAFETY: valid event handle, bounded 200 ms wait.
            unsafe { WaitForSingleObject(ev.0, 200) };
        }
    });
    started.elapsed()
}

/// `LARP_FG_STRICT_CADENCE=1` forces the strict `v0.8.0` FSR cadence gate on MVFG too.
/// By default MVFG uses low-FPS-resilient pacing (matching PascalVODKA 0.7): routine
/// driving frame-time variance and single streaming hitches never drop/cut MVFG.
fn mvfg_relaxed_cadence() -> bool {
    static RELAXED: OnceLock<bool> = OnceLock::new();
    *RELAXED.get_or_init(|| {
        let strict = std::env::var("LARP_FG_STRICT_CADENCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
        if strict {
            tracing::info!("MVFG pacing: strict cadence forced (LARP_FG_STRICT_CADENCE=1)");
        }
        !strict
    })
}

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t)),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Reuses idle copies of the same shape, or makes a pair in a free slot.
/// If all slots are held by lists or presents, this frame skips generation.
fn input_copies(epoch: u64, depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made_for = [like(depth_desc), like(vectors_desc)];
    let mut pool = current_inputs(&COPIES, &INPUT_EPOCH, epoch)?;
    if !wants_inputs() {
        return None;
    }
    // Arm before allocation, including reuse and failed or stale recordings.
    TRIM.store(true, Release);
    let replace = match copy_slot(&pool, |copies| copies.made_for == made_for)? {
        CopySlot::Reuse(index) => {
            let copies = pool[index].clone();
            crate::host::note_used(&copies.used);
            let old = take_old(&mut pool, |c| {
                crate::host::long_ago(c.used.load(Relaxed), COPY_IDLE_MS, COPY_IDLE_FRAMES)
            });
            drop(pool);
            // XeSS and Frame Warp hold the textures, not the pair: wait for the card.
            old.into_iter().for_each(crate::host::retire);
            return Some(copies);
        }
        CopySlot::Replace(index) => Some(index),
        CopySlot::New => None,
    };
    let made = Arc::new(InputCopies {
        depth: texture(&made_for[0], INPUT_REST)?,
        vectors: texture(&made_for[1], INPUT_REST)?,
        made_for,
        used: AtomicU64::new(0),
    });
    crate::host::note_used(&made.used);
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    if let Some(index) = replace {
        let old = std::mem::replace(&mut pool[index], made.clone());
        drop(pool);
        drop(old);
    } else {
        pool.push(made.clone());
    }
    Some(made)
}

fn wants_inputs() -> bool {
    generated_each() != 0 || shared_inputs()
}

fn shared_inputs() -> bool {
    crate::xefg::presents() || crate::framewarp::wants_inputs() || crate::dlss::nr::epoch() != 0
}

fn capture_epoch() -> Option<u64> {
    let epoch = INPUT_EPOCH.load(Acquire);
    if !wants_inputs() {
        return None;
    }
    CAPTURE_DIRTY.store(true, Release);
    Some(epoch)
}

// CopyResource reads every mip, slice and plane. The submitted layout alone
// can be stale at this dispatch, even when it covers the whole texture.
fn guide_transitions(
    [mips, slices, planes]: [u32; 3],
    mut layout_now: impl FnMut(u32) -> Option<u32>,
    mut transition: impl FnMut([u32; 6], u32),
) -> Option<()> {
    for index in 0..mips.checked_mul(slices)?.checked_mul(planes)? {
        let layout = layout_now(index)?;
        if !crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE) {
            transition([index, 0, 0, 0, 0, 0], layout);
        }
    }
    Some(())
}

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    let Some(epoch) = capture_epoch() else { return };
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_copy(d.depth), crate::resource::host_copy(d.vectors)) else {
        missed_upscale_for(epoch, Some(title_list));
        return;
    };
    let Some(copies) = input_copies(epoch, &depth.texture, &vectors.texture) else {
        missed_upscale_for(epoch, Some(title_list));
        return;
    };
    use crate::barriers::{ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, around, holds, record_textures};
    let (mut read, mut restore) = (Vec::new(), Vec::new());
    let distinct_vectors = (depth.texture != vectors.texture).then_some(&vectors);
    for source in std::iter::once(&depth).chain(distinct_vectors) {
        // HostList::uses manages legacy states for layer-owned resources.
        if source.rest().is_some() {
            continue;
        }
        let result = guide_transitions(source.shape(), |i| list.layout_of_now(source, i), |sub, layout| {
            let [mut to, mut back] = around(&source.texture, sub, layout, ACCESS_COPY_SOURCE);
            if holds(layout, ACCESS_SHADER_RESOURCE) {
                to.access[0] = ACCESS_SHADER_RESOURCE;
                back.access[1] = ACCESS_SHADER_RESOURCE;
            }
            read.push(to);
            restore.push(back);
        });
        if result.is_none() {
            missed_upscale_for(epoch, Some(title_list));
            return;
        }
    }
    list.uses(d.depth, &depth, ACCESS_COPY_SOURCE);
    list.uses(d.vectors, &vectors, ACCESS_COPY_SOURCE);
    list.flush_pending_barriers();
    record_textures(&list.list, &read);
    // SAFETY: both guides are copy-readable here. Every list returns our
    // destinations to their resting state and restores the guides below.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, &depth.texture);
        list.list.CopyResource(&copies.vectors, &vectors.texture);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    record_textures(&list.list, &restore);
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    // COPIED resets at each diagnostics report and cannot identify a frame.
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let nr_epoch = crate::dlss::nr::epoch();
    let serial = if nr_epoch == 0 { 0 } else { SERIAL.fetch_add(1, Relaxed) + 1 };
    let camera = title_camera();
    let pose = camera
        .as_ref()
        .and_then(|c| View::validated(c, d.planes, d.fov, d.depth_inverted))
        .map(|v| v.pose());
    let frame = crate::frame::current();
    let before = held(&LAST_DISPATCH).replace((frame, pose));
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: sanitize_fg_scale(d.vectors_scale),
        jitter: sanitize_fg_jitter(d.jitter),
        reset: kept_reset(d.reset, before, frame, pose),
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera,
        consumed: consumed_input(),
        serial,
        nr_epoch,
    };
    let warp = crate::framewarp::active().then(|| {
        let view = inputs.camera.as_ref().filter(|_| !inputs.reset).and_then(|c| View::of(c, &inputs));
        (view, inputs.consumed)
    });
    pending_input(epoch, Some(title_list), Some(inputs), warp);
}

/// Replaces non-finite jitter components with `0.0` before passing them to FG.
fn sanitize_fg_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter.map(|v| if v.is_finite() { v } else { 0.0 })
}

/// Replaces non-finite or zero motion-vector scales with `1.0` before FG.
fn sanitize_fg_scale(scale: [f32; 2]) -> [f32; 2] {
    scale.map(|v| if !v.is_finite() || v == 0.0 { 1.0 } else { v })
}

/// Where a camera stands, its back axis and its vertical field of view
/// (radians): compared for discontinuous camera cuts (two back axes are as
/// far apart as the forward ones).
type Pose = ([f64; 3], [f64; 3], f64);

/// Detects discontinuous camera cuts (teleports, huge rotation jumps, or abrupt FOV changes).
fn is_camera_cut(
    prev_pos: [f64; 3],
    cur_pos: [f64; 3],
    prev_fwd: [f64; 3],
    cur_fwd: [f64; 3],
    prev_fov: f64,
    cur_fov: f64,
) -> bool {
    let dx = cur_pos[0] - prev_pos[0];
    let dy = cur_pos[1] - prev_pos[1];
    let dz = cur_pos[2] - prev_pos[2];
    if dx * dx + dy * dy + dz * dz > 25.0 * 25.0 {
        return true;
    }
    let cos_angle = prev_fwd[0] * cur_fwd[0] + prev_fwd[1] * cur_fwd[1] + prev_fwd[2] * cur_fwd[2];
    if cos_angle < 0.707 {
        return true;
    }
    (cur_fov - prev_fov).abs() > 0.25 * prev_fov
}

/// The title's frame ([`crate::frame::current`]) and camera at its last
/// upscaler dispatch whose inputs were copied ([`kept_reset`]).
static LAST_DISPATCH: Mutex<Option<(u64, Option<Pose>)>> = Mutex::new(None);

/// Whether frame generation takes the reset the title asked with its
/// upscaler dispatch. The title asks one with most of its upscales, cut or
/// not, so it stands only where a cut is not ruled out: no dispatch the
/// frame before, a camera not known, or a cut since that dispatch. The
/// upscaler itself still takes every reset the title asks.
fn kept_reset(asked: bool, before: Option<(u64, Option<Pose>)>, frame: u64, now: Option<Pose>) -> bool {
    let (Some((then, Some(a))), Some(b)) = (before, now) else {
        return asked;
    };
    asked && (frame > then.saturating_add(1) || is_camera_cut(a.0, b.0, a.1, b.1, a.2, b.2))
}

/// A miss replaces only this recording. An abandoned list cannot erase
/// a previous submission, and a missing list publishes no queue entry.
pub(crate) fn missed_upscale(title_list: Option<This>) {
    if let Some(epoch) = capture_epoch() {
        missed_upscale_for(epoch, title_list);
    }
}

fn missed_upscale_for(epoch: u64, title_list: Option<This>) {
    let warp = crate::framewarp::active().then(|| (None, consumed_input()));
    pending_input(epoch, title_list, None, warp);
}

#[derive(Debug, PartialEq, Eq)]
enum Publication {
    Stale,
    Accepted { cut: bool },
}

fn pending_input(
    epoch: u64,
    title_list: Option<This>,
    mut inputs: Option<Inputs>,
    warp: Option<(Option<View>, crate::framewarp::ConsumedInput)>,
) -> Publication {
    let key = title_list.filter(|list| !list.is_null()).map_or(0, |list| crate::list::submitted_as(list) as usize);
    publish_current(&PENDING, &INPUT_EPOCH, epoch, wants_inputs, |pending| {
        CAPTURE_DIRTY.store(true, Release);
        let cut = if key == 0 {
            true
        } else {
            let prior = pending.iter_mut().find(|(k, _)| *k == key).map(|(_, item)| item);
            carry_reset(prior, &mut inputs, |i| &mut i.reset);
            let cut = inputs.as_ref().is_none_or(|i| i.reset);
            record_pending(pending, key, inputs);
            PENDING_ANY.store(true, Relaxed);
            cut
        };
        if let Some((view, consumed)) = warp {
            crate::framewarp::publish_view(view.filter(|_| !cut), consumed);
        }
        cut
    })
}

fn publish_current<T>(
    lock: &Mutex<T>,
    epoch: &AtomicU64,
    captured: u64,
    demand: impl FnOnce() -> bool,
    publish: impl FnOnce(&mut T) -> bool,
) -> Publication {
    let Some(mut pending) = current_inputs(lock, epoch, captured) else {
        return Publication::Stale;
    };
    if !demand() {
        return Publication::Stale;
    }
    let cut = publish(&mut pending);
    Publication::Accepted { cut }
}

fn discard_pending<T>(pending: &mut Vec<(usize, Option<T>)>, key: usize) {
    pending.retain(|(k, _)| *k != key);
}

/// A discarded recording never reaches submitted(). Its pointer can be
/// reused for a list with no upscale at all, including a recycled back list.
pub(crate) fn discard_recording(list: This) {
    if PENDING_ANY.load(Relaxed) {
        let mut pending = held(&PENDING);
        let before = pending.len();
        discard_pending(&mut pending, list as usize);
        if pending.len() < before {
            UNSUBMITTED.fetch_add(1, Relaxed);
        }
        PENDING_ANY.store(!pending.is_empty(), Relaxed);
    }
}

fn record_pending<T>(pending: &mut Vec<(usize, Option<T>)>, key: usize, inputs: Option<T>) {
    // One entry per live recording, removed at submit, list reset or drop.
    // The copy pool limits the GPU resources. Misses still need their list
    // identity, since other recordings can be submitted first or abandoned.
    discard_pending(pending, key);
    pending.push((key, inputs));
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    submit_pending(&mut pending, lists, |mut inputs| {
        let mut submitted = held(&SUBMITTED);
        // A dispatch no present took: its reset still counts.
        carry_reset(submitted.as_mut(), &mut inputs, |i| &mut i.reset);
        *submitted = Some(inputs);
    });
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

fn submit_pending<T>(pending: &mut Vec<(usize, Option<T>)>, lists: &[This], mut submit: impl FnMut(Option<T>)) {
    for &list in lists {
        if let Some(i) = pending.iter().position(|(k, _)| *k == list as usize) {
            submit(pending.remove(i).1);
        }
    }
}

/// What XeSS frame generation ([`crate::xefg`]) takes of the frame the title presents next.
pub(crate) struct XefgInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) vectors: ID3D12Resource,
    pub(crate) vectors_size: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) reset: bool,
    pub(crate) depth_inverted: bool,
    pub(crate) vectors_jittered: bool,
    pub(crate) vectors_at_output: bool,
    pub(crate) camera: Option<([[f32; 4]; 4], [[f32; 4]; 4])>,
}

/// What neural rendering ([`crate::dlss::nr`]) reads of the frame the title
/// presents next.
pub(crate) struct NrInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) vectors: ID3D12Resource,
    /// The part of the depth texture the frame uses.
    pub(crate) render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    pub(crate) vectors_size: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) reset: bool,
    pub(crate) depth_inverted: bool,
    /// Which dispatch they are of ([`Inputs::serial`]).
    pub(crate) serial: u64,
    /// The share of the copies: kept until the list that names them has
    /// run, or the pool writes them again.
    pub(crate) hold: Box<dyn std::any::Any + Send>,
}

/// The inputs of the last frame submitted, for neural rendering, which
/// runs at the present before any generator or Frame Warp: left where they
/// are, for the generator or warp that takes them at the same present, and
/// taken where none will (so a reset no present took is not counted
/// twice). Our copies rest in [`INPUT_REST`] between lists.
pub(crate) fn peek_for_nr(epoch: u64) -> Option<NrInputs> {
    let taken_later = crate::xefg::presents()
        || wanted().1 != 0
        || generated_each() != 0
        || crate::framewarp::active();
    read_nr(&mut held(&SUBMITTED), taken_later, |i| {
        if i.nr_epoch != epoch {
            return None;
        }
        Some(NrInputs {
            depth: i.copies.depth.clone(),
            vectors: i.copies.vectors.clone(),
            render: i.render,
            vectors_size: i.vectors_size,
            vectors_scale: i.vectors_scale,
            reset: i.reset,
            depth_inverted: i.depth_inverted,
            serial: i.serial,
            hold: Box::new(i.copies.clone()),
        })
    })
}

// Preserve both the input and an explicit miss for a later consumer.
// In particular take_submitted must still notify Frame Warp on a miss.
fn read_nr<T, R>(submitted: &mut Option<Option<T>>, shared: bool, read: impl FnOnce(&T) -> Option<R>) -> Option<R> {
    let result = submitted.as_ref().and_then(Option::as_ref).and_then(read);
    if !shared {
        *submitted = None;
    }
    result
}

pub(crate) fn release_nr_inputs() {
    TRIM.store(true, Release);
    clean_idle_inputs();
}

/// The inputs of the last frame submitted, taken. Our copies rest in [`INPUT_REST`] between lists.
pub(crate) fn take_for_xefg() -> Option<XefgInputs> {
    let i = take_submitted()?;
    let camera = i
        .camera
        .as_ref()
        .and_then(|c| View::of(c, &i))
        .map(|v| (single(&v.from_world), single(&v.to_clip)));
    Some(XefgInputs {
        depth: i.copies.depth.clone(),
        vectors: i.copies.vectors.clone(),
        vectors_size: i.vectors_size,
        vectors_scale: i.vectors_scale,
        jitter: i.jitter,
        reset: i.reset,
        depth_inverted: i.depth_inverted,
        vectors_jittered: i.vectors_jittered,
        vectors_at_output: i.vectors_at_output,
        camera,
    })
}

/// Takes the submitted upscaler depth + camera inputs for Reflex 2 Frame Warp
/// when frame generation is not consuming them.
pub(crate) fn take_for_framewarp() -> Option<crate::framewarp::WarpFrameInputs> {
    let i = take_submitted()?;
    let view = i.camera.as_ref().and_then(|c| View::of(c, &i))?;
    Some(crate::framewarp::WarpFrameInputs {
        depth: i.copies.depth.clone(),
        depth_size: i.render,
        depth_inverted: i.depth_inverted,
        reset: i.reset,
        view,
        consumed: i.consumed,
    })
}

/// Warped HUDless texture produced inside `streamline_frame` when Frame Warp is
/// active alongside DLSS FG / MFG-Unlocker, consumed immediately by `host::present`
/// so Streamline's `HUDLessColor` tag and the swapchain backbuffer stay identical.
static SL_WARPED: Mutex<Option<ID3D12Resource>> = Mutex::new(None);

pub(crate) fn take_streamline_warped() -> Option<ID3D12Resource> {
    held(&SL_WARPED).take()
}

/// The state our input copies rest in between lists.
pub(crate) const XEFG_INPUT_STATE: D3D12_RESOURCE_STATES = INPUT_REST;

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub(crate) fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
pub(crate) struct View {
    /// Camera space to the world, and back.
    pub(crate) to_world: M4,
    pub(crate) from_world: M4,
    /// Camera space to clip space without jitter, and back.
    pub(crate) to_clip: M4,
    pub(crate) from_clip: M4,
    pub(crate) near: f32,
    pub(crate) far: f32,
    /// Radians.
    pub(crate) fov: f32,
    pub(crate) aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        Self::validated(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    pub(crate) fn validated(camera: &Camera, planes: [f32; 2], dispatch_fov: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(dispatch_fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    pub(crate) fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    // On a reset both transforms must use the current camera, even if a
    // previous present left a view behind (vaststudios #672, e52c97c1).
    fn set_history(&self, constants: &mut crate::streamline::Constants, earlier: Option<&View>, reset: bool) -> bool {
        let previous = earlier.filter(|_| !reset);
        let before = previous.unwrap_or(self);
        constants.clip_to_prev_clip = single(&self.clip_to_clip_of(before));
        constants.prev_clip_to_clip = single(&before.clip_to_clip_of(self));
        constants.reset = u8::from(previous.is_none());
        previous.is_none()
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }

    fn pose(&self) -> Pose {
        let row = |i: usize| [self.to_world[i][0], self.to_world[i][1], self.to_world[i][2]];
        (row(3), row(2), f64::from(self.fov))
    }
}

/// A list of ours and its allocator, and our fence's value behind its
/// last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    zones: crate::cardzones::OnList,
    sent_at: crate::cardzones::Sending,
    zones_landed: bool,
}

/// Number of picture slots in the dedicated-queue MVFG ring: covers up to 3
/// graphics-queue frames in flight plus 1 slot actively paced on `present_queue`.
const MVFG_RING: usize = 4;

/// One frame's kept picture, generated pictures, and copied overlay planes.
struct PictureSlot {
    kept: Arc<ID3D12Resource>,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
}

/// The pictures of ours a frame goes through: 2 ping-pong slots in single-queue
/// mode or `MVFG_RING` (4) slots when `present_queue` decouples MVFG flips from
/// `queues[GRAPHICS]`.
struct Pictures {
    slots: Vec<PictureSlot>,
    made_for: (u32, u32, i32),
    generated_each: usize,
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// An MVFG frame whose generation was submitted on `queues[GRAPHICS]` (`gen_fence`)
/// and is queued for GPU-completion-anchored pacing on `present_queue`.
struct PacerJob {
    pictures: Arc<Pictures>,
    slot: usize,
    each: u32,
    gen_fence: u64,
    history_only: bool,
    cpu_interval: Duration,
    swap_chain: IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
}

/// What FSR's context is made for: one is made again when any of it
/// changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]).
    flags: u32,
}

/// Maximum per-frame turn limit when rate-based (`LARP_FG_TURN_RESET_RATE`) is active,
/// so instant cutscene camera cuts still reset MVFG history while rapid mouse flicks
/// at 14-20 FPS do not collapse MVFG cadence.
const TURN_RESET_RATE_CAP_DEG: f32 = 45.0;

fn turn_threshold_degrees(per_frame_deg: f32, deg_per_sec: f32, step: Duration) -> f32 {
    if deg_per_sec > 0.0 {
        let dt = step.as_secs_f32().clamp(0.004, 0.25);
        (deg_per_sec * dt).clamp(per_frame_deg.max(0.0), TURN_RESET_RATE_CAP_DEG)
    } else {
        per_frame_deg
    }
}

/// `LARP_FG_TURN_RESET` (degrees/frame, default off) or `LARP_FG_TURN_RESET_RATE`
/// (degrees/second, default off): when the camera's forward axis turns more than the
/// threshold between two of the title's frames, the generation is reset, so the
/// generated frames show the title's picture instead of a warp whose motion is too
/// large to fill (smeared blocks on a fast mouse flick at a low base rate).
fn turned_too_far(earlier: &View, view: &View, step: Duration) -> bool {
    static LIMITS: OnceLock<(f32, f32)> = OnceLock::new();
    let (per_frame, per_sec) = *LIMITS.get_or_init(|| {
        let degrees = std::env::var("LARP_FG_TURN_RESET")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(0.0);
        let rate = std::env::var("LARP_FG_TURN_RESET_RATE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(0.0);
        if rate > 0.0 {
            tracing::info!(
                "frame generation: reset when the camera turns faster than {rate} deg/s (LARP_FG_TURN_RESET_RATE, floor {degrees} deg/frame, cap {TURN_RESET_RATE_CAP_DEG} deg/frame)"
            );
        } else if degrees > 0.0 {
            tracing::info!(
                "frame generation: reset when the camera turns more than {degrees} degrees a frame (LARP_FG_TURN_RESET)"
            );
        }
        (degrees, rate)
    });
    let limit = turn_threshold_degrees(per_frame, per_sec, step);
    if limit <= 0.0 {
        return false;
    }
    let (a, b) = (earlier.axes()[2], view.axes()[2]);
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if !(len > 0.0) {
        return false;
    }
    let cos = (dot / len).clamp(-1.0, 1.0);
    cos.acos().to_degrees() > limit
}

/// The generator's context (FSR's, AMD's runtime's; or MVFG's, the
/// layer's own), and what it was made for.
struct Feature {
    of: Of,
    made_for: Made,
    generator: Generator,
}

enum Of {
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated { slot: usize, index: usize },
    Kept(usize),
}

impl Shown {
    fn is_kept(self) -> bool {
        matches!(self, Shown::Kept(_))
    }
}

// As in dlss/nr.rs, a removed device completes no work, even at sent zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Finished(u64);

fn completion(value: u64) -> Option<Finished> {
    (value != u64::MAX).then_some(Finished(value))
}

fn next_signal(sent: u64) -> Option<u64> {
    sent.checked_add(1).filter(|&n| n != u64::MAX)
}

fn retire_completed<T>(holds: &mut Vec<(u64, T)>, finished: Finished) {
    holds.retain(|(target, _)| *target > finished.0);
}

// An inactive presenter can still have tag lists in flight. Take the
// whole pool after the last submission so the caller can drop it unlocked.
fn take_stopped_lists<T>(finished: Finished, sent: u64, lists: &mut Vec<T>) -> Option<Vec<T>> {
    (finished.0 >= sent).then(|| std::mem::take(lists))
}

#[derive(Debug, PartialEq, Eq)]
enum ResizeError {
    Removed(usize),
    TimedOut([u64; 2]),
}

// Sample time before observing both owners so the boundary always gets a final poll.
fn preflight(
    sent: [u64; 2],
    deadline: Instant,
    mut now: impl FnMut() -> Instant,
    mut observe: impl FnMut() -> [u64; 2],
    mut sleep: impl FnMut(Duration),
) -> Result<[Finished; 2], ResizeError> {
    loop {
        let at = now();
        let values = observe();
        let done = [
            completion(values[0]).ok_or(ResizeError::Removed(0))?,
            completion(values[1]).ok_or(ResizeError::Removed(1))?,
        ];
        if done[0].0 >= sent[0] && done[1].0 >= sent[1] {
            return Ok(done);
        }
        if at >= deadline {
            return Err(ResizeError::TimedOut(values));
        }
        sleep((deadline - at).min(Duration::from_micros(200)));
    }
}

#[derive(Default)]
struct Cadence {
    arrival: Option<Instant>,
    interval: Option<Duration>,
    kept: Option<Instant>,
    // Keep the scheduled time separate from the actual entry (wake jitter).
    kept_due: Option<Instant>,
    paired: bool,
}

impl Cadence {
    #[cfg(test)]
    fn arrive(&mut self, now: Instant, focused: bool) -> Option<Duration> {
        self.arrive_with(now, focused, false)
    }

    fn arrive_with(&mut self, now: Instant, focused: bool, relaxed: bool) -> Option<Duration> {
        if !focused {
            *self = Self::default();
            return None;
        }
        let step = now.saturating_duration_since(self.arrival.replace(now)?);
        let wipe_limit = if relaxed { Duration::from_millis(500) } else { Duration::from_millis(100) };
        if step > wipe_limit {
            *self = Self { arrival: Some(now), ..Self::default() };
            return None;
        }
        let sample = step.clamp(Duration::from_millis(4), Duration::from_millis(100));
        self.interval = Some(self.interval.map_or(sample, |prev| (prev + sample) / 2));
        Some(step)
    }

    fn permit(&self, now: Instant, caught_up: bool) -> bool {
        self.permit_with(now, caught_up, false)
    }

    fn permit_with(&self, now: Instant, caught_up: bool, relaxed: bool) -> bool {
        let Some(interval) = self.interval else { return false };
        if relaxed {
            return true;
        }
        if caught_up { return false; }
        let Some(kept) = self.kept else { return true };
        let elapsed = now.saturating_duration_since(kept);
        let tolerance = interval / 4;
        // A real-only recovery breaks the pair. Its next arrival may be a
        // full interval later, so only enforce the lower bound in that case.
        elapsed >= tolerance && (!self.paired || elapsed <= interval - tolerance)
    }

    fn earliest_real(&self) -> Option<Instant> {
        self.kept?.checked_add(self.interval? / 4)
    }
}

#[derive(Clone, Copy, Debug)]
enum Show {
    NotSubmitted,
    Called { entered: Instant, returned: Instant, hr: i32 },
}

impl Show {
    fn due(self, interval: Duration, previous: Option<Instant>) -> Option<Instant> {
        match self {
            Self::Called { entered, hr: 0, .. } => Some(cadence_due(previous, entered, interval / 2)),
            _ => None,
        }
    }

    /// Anchor the kept deadline to when `Present` returned rather than entered,
    /// so a blocking `Present` never causes `Kept` to fire 0 ms later.
    fn due_from_return(self, interval: Duration, previous: Option<Instant>) -> Option<Instant> {
        match self {
            Self::Called { returned, hr: 0, .. } => Some(cadence_due(previous, returned, interval / 2)),
            _ => None,
        }
    }
}

// Adapted from larp-more-better v0.8.0 (b72e757d06, GPL-3.0-or-later).
// The generated picture goes straight to Present here, so advance the previous
// kept deadline by two steps. Recover lag gradually, with a 3/4-step floor
// after actual entry and a half-step limit on debt carried into the next pair.
fn cadence_due(previous: Option<Instant>, entered: Instant, step: Duration) -> Instant {
    let ideal = entered + step;
    let Some(previous) = previous else { return ideal };
    let next = previous + step;
    let lagging = next.saturating_duration_since(entered) > step / 2;
    let paced = next + if lagging { step * 7 / 8 } else { step };
    let floor = step * 3 / 4;
    paced.clamp(entered + floor, ideal + step / 2)
}

fn focused_window(swap_chain: &IDXGISwapChain3) -> bool {
    // SAFETY: query the live chain and compare window handles without taking focus.
    unsafe {
        swap_chain.GetHwnd().ok().is_none_or(|hwnd| {
            let fg = windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow();
            fg.0.is_null() || fg == hwnd
        })
    }
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    last_return: Option<Instant>,
    owner: Generator,
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours on `queues[GRAPHICS]`.
    sent: u64,
    lists: Vec<OwnList>,
    /// Dedicated present-queue fence, command lists, and retirements (for
    /// GPU-completion-anchored MVFG flips on `host.present_queue`).
    present_fence: ID3D12Fence,
    present_sent: u64,
    present_lists: Vec<OwnList>,
    present_retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// Last `present_fence` value that read each `pictures.slots[slot]` on
    /// `host.present_queue`; `queues[GRAPHICS]` waits behind it before overwriting
    /// that slot (covers legacy `show()` FSR/strict 2-slot mode and timeout edges).
    slot_present_fence: [u64; MVFG_RING],
    pictures: Option<Arc<Pictures>>,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    warp_field: Option<crate::framewarp::field::Field>,
    field_refused: bool,
    stretched: Option<(ID3D12Resource, [u32; 2], i32)>,
    /// Things lists of ours name, each until our graphics fence passes its value.
    retiring: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// Queued pictures waiting for their paced presentation time (single-queue mode):
    /// 1 kept picture at 2x (FSR / MVFG 2x), or remaining generated pictures followed
    /// by the kept picture at 3x-4x (MVFG).
    waiting: smallvec::SmallVec<[(Instant, Shown); 4]>,
    /// Queued MVFG frames waiting for GPU-completion-anchored presentation on
    /// `host.present_queue`.
    async_jobs: std::collections::VecDeque<PacerJob>,
    /// Slot currently held by `pacer` outside `PRESENTING` (`(pictures_ptr, slot)`).
    active_slot: Option<(usize, usize)>,
    /// Monotonic epoch bumped on resize/off/switch so unlocked `pacer` aborts stale work.
    async_epoch: u64,
    /// True while `pacer` is driving an `async_job` unlocked.
    pacer_busy: bool,
    /// GPU-completion-based interval tracking owned by `pacer`.
    gpu_last_done: Option<Instant>,
    gpu_period: Option<Duration>,
    last_gpu_flip: Option<Instant>,
    /// Already-signaled GPU fence values of submitted `Kept` pictures (oldest first),
    /// used by MVFG lock-free backpressure to cap GPU queue depth before `Present(Kept)`
    /// stalls inside DXGI.
    kept_fences: std::collections::VecDeque<u64>,
    cadence: Cadence,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    failures: u32,
    kept_slot: usize,
    kept_failures: u32,
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Told when [`Presenting::waiting`] or [`Presenting::async_jobs`] gains work.
static WAITING: Condvar = Condvar::new();

/// Told by `pacer` whenever an async slot finishes or `pacer_busy` clears.
static PACER_IDLE: Condvar = Condvar::new();

impl Presenting {
    fn new(owner: Generator, host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let present_fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        Some(Presenting {
            last_return: None,
            owner,
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            lists: Vec::new(),
            present_fence,
            present_sent: 0,
            present_lists: Vec::new(),
            present_retiring: Vec::new(),
            slot_present_fence: [0; MVFG_RING],
            pictures: None,
            feature: None,
            refused: None,
            warp_field: None,
            field_refused: false,
            stretched: None,
            retiring: Vec::new(),
            waiting: smallvec::SmallVec::new(),
            async_jobs: std::collections::VecDeque::with_capacity(MVFG_RING),
            active_slot: None,
            async_epoch: 0,
            pacer_busy: false,
            gpu_last_done: None,
            gpu_period: None,
            last_gpu_flip: None,
            kept_fences: std::collections::VecDeque::with_capacity(8),
            cadence: Cadence::default(),
            earlier: None,
            anew: true,
            failures: 0,
            kept_slot: 0,
            kept_failures: 0,
        })
    }

    fn observe(&self) -> u64 {
        // SAFETY: a live fence belonging to this owner.
        unsafe { self.fence.GetCompletedValue() }
    }

    fn observe_present(&self) -> u64 {
        // SAFETY: a live fence belonging to this owner.
        unsafe { self.present_fence.GetCompletedValue() }
    }

    fn reap_present(&mut self) -> Finished {
        let value = self.observe_present();
        let Some(done) = completion(value) else {
            crate::host::fail_hr(DXGI_ERROR_DEVICE_REMOVED, format_args!(
                "{:?} present reap: device removed, sent {}, observed {value}", self.owner, self.present_sent
            ));
        };
        retire_completed(&mut self.present_retiring, done);
        done
    }

    fn slot_in_use(&self, pictures: &Arc<Pictures>, slot: usize) -> bool {
        let ptr = Arc::as_ptr(pictures) as usize;
        self.active_slot == Some((ptr, slot))
            || self.async_jobs.iter().any(|j| Arc::as_ptr(&j.pictures) as usize == ptr && j.slot == slot)
    }

    fn reset_gpu_pacing(&mut self) {
        self.gpu_last_done = None;
        self.gpu_period = None;
        self.last_gpu_flip = None;
    }

    fn reap(&mut self) -> Finished {
        let value = self.observe();
        let Some(done) = completion(value) else {
            crate::host::fail_hr(DXGI_ERROR_DEVICE_REMOVED, format_args!(
                "{:?} reap: device removed, sent {}, observed {value}", self.owner, self.sent
            ));
        };
        if self.owner == Generator::Dlss {
            crate::framewarp::finish_private(&self.fence, done.0);
        }
        if !self.lists.is_empty() {
            let mut completed: Vec<usize> = self
                .lists
                .iter()
                .enumerate()
                .filter(|(_, l)| l.sent != 0 && l.sent <= done.0 && !l.zones_landed)
                .map(|(i, _)| i)
                .collect();
            completed.sort_unstable_by_key(|&i| self.lists[i].sent);
            for i in completed {
                let l = &mut self.lists[i];
                crate::cardzones::standalone_landed(crate::queues::GRAPHICS, &l.zones, l.sent_at);
                l.zones_landed = true;
            }
        }
        retire_completed(&mut self.retiring, done);
        if self.owner == Generator::Dlss {
            crate::framewarp::trim_disabled();
            if !crate::framewarp::active() {
                self.warp_field = None;
            }
        }
        done
    }

    fn release_images(&mut self) {
        self.pictures = None;
        self.warp_field = None;
        self.stretched = None;
    }

    fn resize_ready(&mut self, done: Finished) {
        retire_completed(&mut self.retiring, done);
        let done_pres = self.reap_present();
        retire_completed(&mut self.present_retiring, done_pres);
        if !self.waiting.is_empty() || !self.async_jobs.is_empty() {
            self.waiting.clear();
            self.async_jobs.clear();
            self.async_epoch = self.async_epoch.wrapping_add(1);
            wake_pacer();
            CANCELED.fetch_add(1, Relaxed);
        }
        self.reset_cadence();
        self.reset_gpu_pacing();
        self.slot_present_fence = [0; MVFG_RING];
        self.kept_fences.clear();
        self.release_images();
        self.field_refused = false;
        self.feature = None;
        self.refused = None;
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run.
    fn run_tagged(
        &mut self,
        host: &Host,
        zone: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> bool {
        self.run_if_tagged(host, zone, record, |_| true)
    }

    fn run_if_tagged(
        &mut self,
        host: &Host,
        zone: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
        submit: impl FnOnce(&Cadence) -> bool,
    ) -> bool {
        let finished = self.reap().0;
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                            zones: crate::cardzones::OnList::default(),
                            sent_at: crate::cardzones::Sending::default(),
                            zones_landed: true,
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished and `record` records into an open list.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                crate::cardzones::standalone_begin(&own.list, &own.zones, zone);
                record(&own.list);
                crate::cardzones::standalone_end(&own.list, &own.zones);
                own.list.Close()
            })()
        };
        if let Err(error) = recorded {
            own.zones.reset();
            own.zones_landed = true;
            tracing::warn!(%error, "frame generation: a list of ours did not record");
            return false;
        }
        // Recording the back-buffer copy may itself have missed the spacing window.
        if !submit(&self.cadence) {
            own.zones.reset();
            own.zones_landed = true;
            return false;
        }
        // The queue may have accepted the list before signaling failed.
        // Its resources cannot be reclaimed without a completion fence.
        let Some(next) = next_signal(self.sent) else {
            crate::host::fail(format_args!("{:?} signal exhausted at {}", self.owner, self.sent));
        };
        let sent_at = crate::cardzones::standalone_sending(host, crate::queues::GRAPHICS);
        let submitted = time_hitch(HITCH_FG_SUBMIT, || {
            host.run_own(&own.list, &self.fence, next)
        });
        if let Err(error) = submitted {
            crate::host::fail_hr(error.code(), format_args!("frame generation: a submitted list could not be tracked ({error})"));
        }
        self.sent = next;
        own.sent = self.sent;
        own.sent_at = sent_at;
        own.zones_landed = false;
        true
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    fn relaxed_cadence(&self) -> bool {
        self.owner == Generator::Mvfg && mvfg_relaxed_cadence()
    }

    fn mvfg_fence_to_wait(&mut self, max_inflight: usize) -> Option<(ID3D12Fence, u64)> {
        if !self.relaxed_cadence() {
            return None;
        }
        let done = self.observe();
        let target = excess_kept_fence(&mut self.kept_fences, !self.waiting.is_empty(), done, max_inflight)?;
        Some((self.fence.clone(), target))
    }

    /// Records with `record` into a list of ours whose last present-queue run has
    /// finished, executes it on `host.present_queue`, and signals `self.present_fence`.
    fn run_present(
        &mut self,
        host: &Host,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Option<(ID3D12Fence, u64)> {
        let finished = self.reap_present().0;
        let index = match self.present_lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                            zones: crate::cardzones::OnList::default(),
                            sent_at: crate::cardzones::Sending::default(),
                            zones_landed: true,
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.present_lists.push(list);
                        self.present_lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host present list");
                        return None;
                    }
                }
            }
        };
        let own = &mut self.present_lists[index];
        // SAFETY: the list's last run on `present_queue` has finished.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        if let Err(error) = recorded {
            tracing::warn!(%error, "frame generation: a present list did not record");
            return None;
        }
        let Some(next) = next_signal(self.present_sent) else {
            crate::host::fail(format_args!("{:?} present signal exhausted at {}", self.owner, self.present_sent));
        };
        let submitted = time_hitch(HITCH_FG_SUBMIT, || {
            host.run_on_present_queue(&own.list, &self.present_fence, next)
        });
        if let Err(error) = submitted {
            crate::host::fail_hr(
                error.code(),
                format_args!("frame generation: a submitted present list could not be tracked ({error})"),
            );
        }
        self.present_sent = next;
        own.sent = next;
        Some((self.present_fence.clone(), next))
    }

    fn retire_present(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.present_retiring.push((self.present_sent, thing));
    }

    /// Presents one picture from an async `PacerJob` on `host.present_queue`,
    /// returning the DXGI outcome and the `present_fence` value to await unlocked.
    fn show_async_picture(
        &mut self,
        host: &Host,
        pictures: &Arc<Pictures>,
        swap_chain: &IDXGISwapChain3,
        window: ([u32; 2], DXGI_FORMAT),
        shown: Shown,
    ) -> (Show, Option<(ID3D12Fence, u64)>) {
        let slot_idx = match shown {
            Shown::Kept(s) | Shown::Generated { slot: s, .. } => s,
        };
        let Some(pic_slot) = pictures.slots.get(slot_idx) else {
            return (Show::NotSubmitted, None);
        };
        let source = match shown {
            Shown::Kept(_) => pic_slot.kept.as_ref(),
            Shown::Generated { index, .. } => match pic_slot.generated.get(index) {
                Some(tex) => tex,
                None => return (Show::NotSubmitted, None),
            },
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = swap_chain.GetCurrentBackBufferIndex();
            swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else {
            return (Show::NotSubmitted, None);
        };
        let (size, format) = window;
        let whole = [pictures.made_for.0, pictures.made_for.1] == size;
        let mut panel = None;
        let Some(fence_signal) = self.run_present(host, |list| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's current buffer.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: open list, current back buffer, and pictures resting in PICTURE_REST / OVER_REST.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pic_slot.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(
                            host,
                            list,
                            &back,
                            size,
                            format,
                            source,
                            DXGI_FORMAT(pictures.made_for.2),
                            crate::planes::Layer::Scene,
                        );
                    }
                    for (plane, viewed) in &pic_slot.over {
                        crate::planes::record(
                            host,
                            list,
                            &back,
                            size,
                            format,
                            plane,
                            *viewed,
                            crate::planes::Layer::Overlay,
                        );
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        }) else {
            return (Show::NotSubmitted, None);
        };
        record_slot_present(&mut self.slot_present_fence, slot_idx, self.present_sent);
        self.retire_present(Box::new(pictures.clone()));
        if let Some(panel) = panel {
            self.retire_present(Box::new(panel.submitted()));
        }
        let _zone = larp_tracy::zone!("frame generation: async present_queue Present");
        let (sync_interval, flags) = crate::host::present_params();
        let entered = Instant::now();
        let hr = {
            let _guard = host.present_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the list submitted above on `present_queue` filled the current back buffer.
            let hr = unsafe { swap_chain.Present(sync_interval, flags) };
            host.signal_present_done();
            hr
        };
        let returned = Instant::now();
        let present_us = returned.duration_since(entered).as_micros() as u64;
        crate::host::note_hitch_us(HITCH_FG_PACER_PRESENT, present_us);
        note_present_us(true, present_us);
        crate::host::presented(hr);
        ATTEMPTS.fetch_add(1, Relaxed);
        if hr.0 == 0 {
            if let Some(previous) = self.last_return.replace(returned) {
                GAP_BINS[gap_bin(returned.duration_since(previous).as_micros())].fetch_add(1, Relaxed);
            }
            if let Shown::Generated { index, .. } = shown {
                GENERATED_PRESENTED.fetch_add(1, Relaxed);
                PACING_GEN_SHOWN.fetch_add(1, Relaxed);
                OBSERVED.accepted(Backend::Mvfg, index);
            }
        } else {
            REJECTED.fetch_add(1, Relaxed);
        }
        match hr.0 {
            0 => &PRESENTED,
            n if n > 0 => &STATUS,
            _ => &ERRORS,
        }
        .fetch_add(1, Relaxed);
        (Show::Called { entered, returned, hr: hr.0 }, Some(fence_signal))
    }

    /// Shows one of our pictures: put into the swap chain's buffer on a
    /// list of ours, with the planes over it, then presented.
    fn show(&mut self, host: &Host, shown: Shown, mark_reflex: bool, on_pacer: bool) -> Show {
        let Some(pictures) = self.pictures.clone() else { return Show::NotSubmitted };
        let relaxed = self.relaxed_cadence();
        let slot_idx = match shown {
            Shown::Kept(s) | Shown::Generated { slot: s, .. } => s,
        };
        let Some(pic_slot) = pictures.slots.get(slot_idx) else { return Show::NotSubmitted };
        let source = match shown {
            Shown::Kept(_) => pic_slot.kept.as_ref(),
            Shown::Generated { index, .. } => &pic_slot.generated[index],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return Show::NotSubmitted };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size;
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let dedicated_pq = host.has_dedicated_present_queue();
        let ran = if dedicated_pq {
            if !(shown.is_kept() || relaxed || self.cadence.permit(Instant::now(), false)) {
                false
            } else {
                host.present_queue_wait_fence(&self.fence, self.sent);
                self.run_present(host, |list| {
                    let mut state = D3D12_RESOURCE_STATE_PRESENT;
                    let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                        if *state != next {
                            // SAFETY: an open list of ours and the swap chain's
                            // current buffer, in the state the list left it in.
                            unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                            *state = next;
                        }
                    };
                    // SAFETY: an open list of ours on `present_queue`, the swap chain's
                    // current buffer and textures of ours in their states of rest.
                    unsafe {
                        if whole {
                            to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                            list.CopyResource(&back, source);
                        }
                        if !whole || !pic_slot.over.is_empty() {
                            to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                            if !whole {
                                crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), crate::planes::Layer::Scene);
                            }
                            for (plane, viewed) in &pic_slot.over {
                                crate::planes::record(host, list, &back, size, format, plane, *viewed, crate::planes::Layer::Overlay);
                            }
                        }
                        if crate::overlay::shown() {
                            to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                            panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                        }
                        to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
                    }
                })
                .is_some()
            }
        } else {
            let zone = match self.owner {
                Generator::Mvfg => "layer: frame generation present (MVFG)",
                Generator::Fsr => "layer: frame generation present (FSR)",
                Generator::Dlss => "layer: frame generation present (DLSS)",
            };
            self.run_if_tagged(host, zone, |list| {
                let mut state = D3D12_RESOURCE_STATE_PRESENT;
                let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                    if *state != next {
                        // SAFETY: an open list of ours and the swap chain's
                        // current buffer, in the state the list left it in.
                        unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                        *state = next;
                    }
                };
                // SAFETY: an open list of ours, the swap chain's current buffer
                // and textures of ours in their states of rest.
                unsafe {
                    if whole {
                        to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                        list.CopyResource(&back, source);
                    }
                    if !whole || !pic_slot.over.is_empty() {
                        to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                        if !whole {
                            crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), crate::planes::Layer::Scene);
                        }
                        for (plane, viewed) in &pic_slot.over {
                            crate::planes::record(host, list, &back, size, format, plane, *viewed, crate::planes::Layer::Overlay);
                        }
                    }
                    if crate::overlay::shown() {
                        to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                        panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                    }
                    to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
                }
            }, |cadence| shown.is_kept() || relaxed || cadence.permit(Instant::now(), false))
        };
        if !ran {
            return Show::NotSubmitted;
        }
        if dedicated_pq {
            record_slot_present(&mut self.slot_present_fence, slot_idx, self.present_sent);
            self.retire_present(Box::new(pictures.clone()));
            if let Some(panel) = panel {
                self.retire_present(Box::new(panel.submitted()));
            }
        } else if let Some(panel) = panel {
            self.retire(Box::new(panel.submitted()));
        }
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        let (sync_interval, flags) = crate::host::present_params();
        let reflex_frame = reflex_present_frame(mark_reflex, crate::reflex::presenting_frame());
        crate::reflex::present_call_begin(reflex_frame);
        // fg_present_ms / fg_pacer_present_ms include the wait for present_lock as well as Present.
        let entered = Instant::now();
        let hr = {
            let _guard = host.present_lock.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the submitted list fills the current buffer of this swap chain.
            let hr = unsafe { self.swap_chain.Present(sync_interval, flags) };
            host.signal_present_done();
            hr
        };
        let returned = Instant::now();
        crate::reflex::present_call_end(reflex_frame);
        let present_us = returned.duration_since(entered).as_micros() as u64;
        if !on_pacer && reflex_frame != 0 {
            crate::tickhold::blocked(reflex_frame, present_us);
        }
        crate::host::note_hitch_us(
            if on_pacer { HITCH_FG_PACER_PRESENT } else { HITCH_FG_PRESENT },
            present_us,
        );
        note_present_us(on_pacer, present_us);
        crate::host::presented(hr);
        ATTEMPTS.fetch_add(1, Relaxed);
        if hr.0 == 0 {
            if let Some(previous) = self.last_return.replace(returned) {
                GAP_BINS[gap_bin(returned.duration_since(previous).as_micros())].fetch_add(1, Relaxed);
            }
            if let Shown::Generated { index, .. } = shown {
                GENERATED_PRESENTED.fetch_add(1, Relaxed);
                PACING_GEN_SHOWN.fetch_add(1, Relaxed);
                let backend = if self.owner == Generator::Mvfg { Backend::Mvfg } else { Backend::Fsr };
                OBSERVED.accepted(backend, index);
            }
        } else {
            REJECTED.fetch_add(1, Relaxed);
        }
        match hr.0 {
            0 => &PRESENTED,
            n if n > 0 => &STATUS,
            _ => &ERRORS,
        }.fetch_add(1, Relaxed);
        tracing::trace!(?entered, ?returned, kept = shown.is_kept(), on_pacer, hr = hr.0, "FSR Present");
        Show::Called { entered, returned, hr: hr.0 }
    }

    /// The next frame has none before it to generate from.
    fn cut(&mut self) {
        OBSERVED.clear();
        self.last_return = None;
        self.earlier = None;
        self.anew = true;
    }

    fn reset_cadence(&mut self) {
        self.cut();
        self.last_return = None;
        self.cadence = Cadence::default();
        self.kept_failures = 0;
    }

    fn real_only(&mut self, host: &Host, slot: usize, reason: &'static str) -> bool {
        tracing::trace!(reason, "FSR real frame only");
        self.cut();
        if !self.relaxed_cadence()
            && let Some(at) = self.cadence.earliest_real()
        {
            wait_for_picture(at);
        }
        self.kept(host, slot, false, false)
    }

    fn kept(&mut self, host: &Host, slot: usize, paired: bool, on_pacer: bool) -> bool {
        let relaxed = self.relaxed_cadence();
        // Paired pictures belong to an earlier frame, whether the pacer
        // delivers them or the title catches up during its next present.
        match deliver_kept(paired, || self.show(host, Shown::Kept(slot), !paired, on_pacer)) {
            Show::Called { entered, returned, hr } => {
                if relaxed {
                    let done = self.observe();
                    while self.kept_fences.front().is_some_and(|&f| f <= done) {
                        self.kept_fences.pop_front();
                    }
                    if self.kept_fences.len() >= 8 {
                        self.kept_fences.pop_front();
                    }
                    self.kept_fences.push_back(self.sent);
                }
                self.cadence.kept = Some(if relaxed { returned } else { entered });
                self.cadence.paired = paired && hr == 0;
                self.kept_failures = if hr < 0 { self.kept_failures.saturating_add(1) } else { 0 };
                if self.kept_failures >= FAILURES_TO_GIVE_UP {
                    give_up(self.owner, format_args!("repeated real Present failures ({hr})"));
                }
                if hr != 0 {
                    self.cut();
                    UNDELIVERED.fetch_add(1, Relaxed);
                    tracing::warn!(hr, "{} real Present did not succeed, suppressing replay", self.owner.name());
                }
                true
            }
            Show::NotSubmitted => {
                SKIP_FAILED.fetch_add(1, Relaxed);
                self.cut();
                if paired {
                    UNDELIVERED.fetch_add(1, Relaxed);
                    give_up(self.owner, format_args!("kept picture undelivered after retry"));
                }
                false
            }
        }
    }

    // Both claimants hold PRESENTING through the deadline and DXGI call.
    fn catch_up(&mut self, host: &Host) -> bool {
        if self.waiting.is_empty() {
            return false;
        }
        self.reap();
        let queued = std::mem::take(&mut self.waiting);
        wake_pacer();
        let mut kept_due = None;
        for (due, kind) in queued {
            match kind {
                Shown::Generated { .. } => {
                    DROPPED.fetch_add(1, Relaxed);
                    PACING_DROPPED_CATCHUP.fetch_add(1, Relaxed);
                }
                Shown::Kept(slot) => {
                    kept_due = Some((due, slot));
                }
            }
        }
        if let Some((due, slot)) = kept_due {
            if !self.relaxed_cadence() {
                wait_for_picture(due);
            }
            LATE.fetch_add(1, Relaxed);
            PACING_LATE.fetch_add(1, Relaxed);
            tracing::trace!(?due, wake = ?Instant::now(), "kept picture claimed by title");
            self.kept(host, slot, true, false);
        }
        true
    }

    /// Our pictures for a frame of this size and format, with `count`
    /// generated ones, `slot_count` ring slots, and our copies for the planes `over` it.
    fn pictures_for(
        &mut self,
        size: [u32; 2],
        format: DXGI_FORMAT,
        count: usize,
        slot_count: usize,
        over: &[Over],
    ) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) = self.pictures.as_ref().filter(|p| {
            p.made_for == key
                && p.generated_each == count
                && p.slots.len() == slot_count
                && p.over_for == over_for
        }) {
            return Some(p.clone());
        }
        if let Some(old) = self.pictures.take() {
            self.retire(Box::new(old));
            self.reap();
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            let kept = Arc::new(texture(&desc, PICTURE_REST)?);
            let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
            let over_copies = over_descs
                .iter()
                .zip(over)
                .map(|(d, plane)| {
                    let mut d = *d;
                    d.Alignment = 0;
                    d.Flags = D3D12_RESOURCE_FLAG_NONE;
                    Some((texture(&d, OVER_REST)?, plane.1))
                })
                .collect::<Option<Vec<_>>>()?;
            slots.push(PictureSlot { kept, generated, over: over_copies });
        }
        let made = Arc::new(Pictures { slots, made_for: key, generated_each: count, over_for });
        if let Some(old) = self.pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        self.slot_present_fence = [0; MVFG_RING];
        self.kept_slot = 0;
        Some(made)
    }
}

/// Makes `generator`'s context for `made`.
fn make_feature(made: Made, generator: Generator) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    if generator == Generator::Mvfg {
        return match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => {
                FEATURES.fetch_add(1, Relaxed);
                tracing::info!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    card_memory_mb = context.memory / (1 << 20),
                    "MVFG frame generation: context made"
                );
                Some(Feature { of: Of::Mvfg(context), made_for: made, generator })
            }
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        };
    }
    // (What the context takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let context = crate::fsrfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render, made.flags);
    memory("right after the frame generation feature is made");
    let context = match context {
        Ok(context) => context,
        Err(why) => {
            tracing::error!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                "FSR frame generation: {why}; the title's frames are presented as they are"
            );
            return None;
        }
    };
    FEATURES.fetch_add(1, Relaxed);
    *held(&FSR_RUNS) = Some(context.provider.clone());
    tracing::info!(
        picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
        render = format_args!("{}x{}", render[0], render[1]),
        flags = format_args!("{:#x}", made.flags),
        version = %context.provider,
        card_memory_mb = context.memory / (1 << 20),
        "FSR frame generation: context made"
    );
    Some(Feature { of: Of::Fsr(context), made_for: made, generator })
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
fn give_up(generator: Generator, why: std::fmt::Arguments) {
    if GAVE_UP[generator.index()].set(why.to_string()).is_ok() {
        if running() == Some(generator) {
            RESERVED_EACH.store(0, Relaxed);
        }
        let after = if ASKED_GENERATOR.load(Relaxed) == 0 {
            "the other generator takes over where it can"
        } else {
            "the title's frames are presented as they are"
        };
        tracing::error!("{} frame generation is off for the rest of the run: {why}; {after}", generator.name());
    }
}

fn keep_inputs(boundary: bool, active: u32, shared: bool, requested: u32) -> bool {
    active != 0 || shared || (!boundary && requested != 0)
}

// A generator boundary invalidates unshared history even when another
// generator is requested. Idle cleanup must also respect a pending start.
fn invalidate_inputs(boundary: bool) {
    let mut pending = held(&PENDING);
    if keep_inputs(boundary, generated_each(), shared_inputs(), wanted().1) {
        return;
    }
    if !CAPTURE_DIRTY.swap(false, Acquire) && !boundary {
        return;
    }
    INPUT_EPOCH.fetch_add(1, Release);
    let old = std::mem::take(&mut *pending);
    PENDING_ANY.store(false, Relaxed);
    let submitted = held(&SUBMITTED).take();
    crate::framewarp::clear_view();
    TRIM.store(true, Release);
    drop(pending);
    drop((old, submitted));
}

fn trim_copies<T>(pool: &Mutex<Vec<Arc<T>>>, retry: &AtomicBool, idle: impl FnOnce() -> bool) {
    let mut pool = match pool.try_lock() {
        Ok(pool) => pool,
        Err(std::sync::TryLockError::WouldBlock) => return,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
    };
    if !idle() {
        return;
    }
    let detached: smallvec::SmallVec<[Arc<T>; COPY_SLOTS]> =
        pool.extract_if(.., |pair| Arc::strong_count(pair) == 1).collect();
    retry.store(!pool.is_empty(), Release);
    drop(pool);
    drop(detached);
}

fn clean_idle_inputs() {
    if generated_each() != 0 || shared_inputs() || wanted().1 != 0 {
        return;
    }
    if CAPTURE_DIRTY.load(Acquire) {
        invalidate_inputs(false);
    }
    if TRIM.load(Acquire) {
        let epoch = INPUT_EPOCH.load(Acquire);
        trim_copies(&COPIES, &TRIM, || {
            INPUT_EPOCH.load(Acquire) == epoch && !wants_inputs() && wanted().1 == 0
        });
    }
}

/// Releases stopped FSR/MVFG state only after both graphics and present fences complete.
fn drop_finished(presenting: &mut Option<Presenting>) {
    if presenting.as_mut().is_some_and(|p| {
        p.async_jobs.is_empty()
            && !p.pacer_busy
            && p.reap().0 >= p.sent
            && p.reap_present().0 >= p.present_sent
    }) {
        *presenting = None;
    }
}

/// Cancels queued async MVFG jobs and waits for `pacer` to leave its unlocked
/// present cycle before handing the swap chain back to direct presentation or resize.
fn drain_async_guard<'a>(mut guard: MutexGuard<'a, Option<Presenting>>) -> MutexGuard<'a, Option<Presenting>> {
    let needs_drain = guard
        .as_ref()
        .is_some_and(|p| !p.async_jobs.is_empty() || p.pacer_busy);
    if !needs_drain {
        return guard;
    }
    if let Some(p) = guard.as_mut() {
        p.async_epoch = p.async_epoch.wrapping_add(1);
        p.async_jobs.clear();
        p.reset_gpu_pacing();
        wake_pacer();
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while guard.as_ref().is_some_and(|p| p.pacer_busy) {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            tracing::warn!("MVFG async pacer drain timed out after 2 s");
            break;
        }
        let (next, _) = PACER_IDLE.wait_timeout(guard, left).unwrap_or_else(|e| e.into_inner());
        guard = next;
    }
    if let Some(p) = guard.as_mut() {
        p.reap_present();
    }
    guard
}

fn drain_async<'a>(guard: MutexGuard<'a, Option<Presenting>>, host: &Host) -> MutexGuard<'a, Option<Presenting>> {
    let guard = drain_async_guard(guard);
    host.graphics_wait_present_done(host.present_done_sent());
    guard
}

fn wait_for_picture(at: Instant) {
    let remaining = at.saturating_duration_since(Instant::now());
    if !remaining.is_zero() {
        std::thread::sleep(remaining);
    }
}

fn deliver_kept(paired: bool, mut show: impl FnMut() -> Show) -> Show {
    let first = show();
    if paired && matches!(first, Show::NotSubmitted) { show() } else { first }
}

fn start_worker(
    slot: &OnceLock<Result<(), String>>,
    spawn: impl FnOnce() -> Result<(), String>,
) -> Result<(), &str> {
    slot.get_or_init(spawn).as_ref().map(|_| ()).map_err(String::as_str)
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
fn switch<'a>(
    mut presenting: MutexGuard<'a, Option<Presenting>>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> (MutexGuard<'a, Option<Presenting>>, u32) {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return (presenting, current);
    }
    if wanted == 0 {
        presenting = drain_async(presenting, host);
        if let Some(p) = presenting.as_mut() {
            // Show the last frame's own picture before the caller presents this one.
            p.catch_up(host);
        }
        RESERVED_EACH.store(0, Relaxed);
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        OBSERVED.clear();
        invalidate_inputs(true);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return (presenting, 0);
    }
    // Drain in-flight async MVFG jobs on any generator OR multiplier change
    // (`MVFG 2x <-> 3x` or `MVFG <-> FSR`) so old-multiplier jobs never mix
    // with reset GPU pacing or double-allocate `MVFG_RING` picture pools.
    presenting = drain_async(presenting, host);
    match presenting.as_mut() {
        Some(p) => {
            if p.owner != generator {
                p.catch_up(host);
                p.owner = generator;
                p.refused = None;
            }
            p.reset_cadence();
            p.reset_gpu_pacing();
            p.failures = 0;
        }
        None => {
            let Some(made) = Presenting::new(generator, host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"));
                return (presenting, 0);
            };
            static PACER: OnceLock<Result<(), String>> = OnceLock::new();
            if let Err(reason) = start_worker(&PACER, || {
                let host = crate::host::host().ok_or("no gameplay host")?;
                std::thread::Builder::new().name("larp-frame-pacer".into())
                    .spawn(move || pacer(host)).map(|_| ()).map_err(|e| e.to_string())
            }) {
                give_up(generator, format_args!("pacer startup failed: {reason}"));
                return (presenting, 0);
            }
            *presenting = Some(made);
        }
    }
    invalidate_inputs(true);
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    (presenting, wanted)
}

fn selected((generator, count): (Generator, u32)) -> Option<Generator> {
    (count != 0).then_some(generator)
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    hudless: Option<Arc<ID3D12Resource>>,
) -> bool {
    let arrival = Instant::now();
    crate::framewarp::finish_direct(host);
    *held(&SL_WARPED) = None;
    if crate::xefg::presents() {
        return false;
    }
    let request = requested();
    let target = with_inputs(request, crate::dlss::on());
    if target.1 != request.1 {
        NATIVE_PAUSED.fetch_add(1, Relaxed);
    }
    let next = selected(target);
    // Resolve the old owner before starting another. Both inactive sides
    // keep draining even on the selected generator's zero-count route.
    if next != Some(Generator::Dlss) && running() == Some(Generator::Dlss) {
        streamline_off(next);
    }
    if !matches!(next, Some(Generator::Fsr | Generator::Mvfg)) {
        let mut fsr = time_hitch(HITCH_FG_LOCK, || held(&PRESENTING));
        if let Some(prev @ (Generator::Fsr | Generator::Mvfg)) = running() {
            (fsr, _) = switch(fsr, host, swap_chain, (window, format), (prev, 0));
        }
        drop_finished(&mut fsr);
    }
    if next != Some(Generator::Dlss) {
        let mut dlss = time_hitch(HITCH_FG_LOCK, || held(&SL_SIDE));
        if let Some(side) = dlss.as_mut()
            && (!side.lists.is_empty() || !side.retiring.is_empty() || side.pictures.is_some()
                || side.stretched.is_some() || side.warp_field.is_some())
            && let Some(lists) = take_stopped_lists(side.reap(), side.sent, &mut side.lists)
        {
            side.release_images();
            drop(dlss);
            drop(lists);
        }
    }
    if next.is_none() {
        clean_idle_inputs();
        return false;
    }
    if target.0 == Generator::Dlss {
        return streamline_frame(host, swap_chain, shown, over, size, window, format, plain, target.1);
    }
    let mut arrival = arrival;
    if target.0 == Generator::Mvfg && mvfg_relaxed_cadence() {
        let limit = mvfg_max_inflight();
        if limit > 0 {
            let wait_target = {
                let mut guard = time_hitch(HITCH_FG_LOCK, || held(&PRESENTING));
                guard.as_mut().and_then(|p| p.mvfg_fence_to_wait(limit))
            };
            if let Some((fence, fence_val)) = wait_target {
                let waited = wait_fence_bounded(&fence, fence_val);
                let us = waited.as_micros() as u64;
                if us > 0 {
                    crate::host::note_hitch_us(crate::host::HITCH_GPU_WAIT, us);
                    PACING_GPU_PACE_US.fetch_add(us, Relaxed);
                    PACING_GPU_PACE_N.fetch_add(1, Relaxed);
                    PACING_GPU_PACE_MAX_US.fetch_max(us, Relaxed);
                }
                arrival = Instant::now();
            }
        }
    }
    let presenting = time_hitch(HITCH_FG_LOCK, || held(&PRESENTING));
    tracing::trace!(?arrival, acquired = ?Instant::now(), "FSR title presenter lock");
    let _zone = larp_tracy::zone!("frame generation: present");
    let (mut presenting, each) = switch(presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    if crate::framewarp::active() {
        // FSR FG takes no distortion field, and this path records no warp.
        crate::framewarp::note(crate::framewarp::WarpState::BlockedByFg);
    }
    let dedicated_mvfg = generator == Generator::Mvfg && host.has_dedicated_present_queue() && mvfg_relaxed_cadence();
    let swap_changed = presenting.as_ref().is_some_and(|p| p.swap_chain != *swap_chain);
    if swap_changed && dedicated_mvfg {
        presenting = drain_async(presenting, host);
    }
    let Some(p) = presenting.as_mut() else { return false };
    let caught_up = if dedicated_mvfg {
        p.reap();
        p.reap_present();
        false
    } else {
        let c = p.catch_up(host);
        if !c {
            p.reap();
        }
        c
    };
    if GAVE_UP[generator.index()].get().is_some() {
        if dedicated_mvfg {
            drop(drain_async(presenting, host));
        }
        return false;
    }
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
        p.reset_cadence();
        p.reset_gpu_pacing();
    }
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    PACING_TITLE.fetch_add(1, Relaxed);
    let relaxed = p.relaxed_cadence();
    let step = p.cadence.arrive_with(arrival, focused_window(swap_chain), relaxed);
    if !dedicated_mvfg
        && let Some(interval) = p.cadence.interval
    {
        PACING_INTERVAL_US.store(interval.as_micros() as u64, Relaxed);
    }
    let inputs = take_submitted();
    // Why this frame is presented as it is, if it is.
    let aside = |mut guard: MutexGuard<'_, Option<Presenting>>, counter: &AtomicU64| {
        counter.fetch_add(1, Relaxed);
        if dedicated_mvfg {
            guard = drain_async(guard, host);
        }
        if let Some(p) = guard.as_mut() {
            p.cut();
            if !relaxed
                && let Some(at) = p.cadence.earliest_real()
            {
                wait_for_picture(at);
            }
            p.cadence.paired = false;
        }
        false
    };
    if plain {
        SKIP_PLAIN.fetch_add(1, Relaxed);
        return aside(presenting, &STEPPED_ASIDE);
    }
    let Some(step) = step else {
        SKIP_STEP.fetch_add(1, Relaxed);
        tracing::trace!("FSR warm-up or discontinuity, presenting real frame");
        if dedicated_mvfg {
            presenting = drain_async(presenting, host);
        }
        if let Some(p) = presenting.as_mut() {
            p.cut();
        }
        return false;
    };
    if !p.cadence.permit_with(Instant::now(), caught_up, relaxed) {
        DROPPED.fetch_add(u64::from(each), Relaxed);
        if caught_up {
            PACING_DROPPED_CATCHUP.fetch_add(u64::from(each), Relaxed);
        } else {
            PACING_DROPPED_PERMIT.fetch_add(u64::from(each), Relaxed);
        }
        p.cut();
        if let Some(at) = p.cadence.earliest_real() {
            wait_for_picture(at);
        }
        p.cadence.kept = Some(Instant::now());
        p.cadence.paired = false;
        return false;
    }
    let Some(inputs) = inputs else {
        SKIP_INPUTS.fetch_add(1, Relaxed);
        return aside(presenting, &NO_INPUTS);
    };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        SKIP_CAMERA.fetch_add(1, Relaxed);
        return aside(presenting, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        picture,
        render: inputs.render,
        flags: crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format),
    };
    if p.refused == Some(wanted) {
        RESERVED_EACH.store(0, Relaxed);
        SKIP_FAILED.fetch_add(1, Relaxed);
        return aside(presenting, failed);
    }
    if p.feature.as_ref().is_some_and(|f| f.made_for != wanted || f.generator != generator) {
        if let Some(old) = p.feature.take() {
            p.retire(Box::new(old));
        }
        p.reap();
    }
    let slot_count = if dedicated_mvfg { MVFG_RING } else { 2 };
    let Some(pictures) = p.pictures_for(size, format, each as usize, slot_count, over) else {
        give_up(generator, format_args!("no textures for the generated frames"));
        SKIP_FAILED.fetch_add(1, Relaxed);
        return aside(presenting, failed);
    };
    let slot = p.kept_slot % pictures.slots.len();
    if dedicated_mvfg && p.slot_in_use(&pictures, slot) {
        let wait_start = Instant::now();
        let deadline = wait_start + Duration::from_millis(200);
        while presenting.as_ref().is_some_and(|p| p.slot_in_use(&pictures, slot)) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            let (next, _) = PACER_IDLE.wait_timeout(presenting, left).unwrap_or_else(|e| e.into_inner());
            presenting = next;
        }
        let us = wait_start.elapsed().as_micros() as u64;
        if us > 0 {
            crate::host::note_hitch_us(crate::host::HITCH_GPU_WAIT, us);
            PACING_GPU_PACE_US.fetch_add(us, Relaxed);
            PACING_GPU_PACE_N.fetch_add(1, Relaxed);
            PACING_GPU_PACE_MAX_US.fetch_max(us, Relaxed);
        }
    }
    let Some(p) = presenting.as_mut() else { return false };
    if dedicated_mvfg && p.slot_in_use(&pictures, slot) {
        SKIP_FAILED.fetch_add(1, Relaxed);
        return aside(presenting, failed);
    }
    p.kept_slot = (slot + 1) % pictures.slots.len();
    let turned = p.earlier.as_ref().is_some_and(|e| turned_too_far(e, &view, step));
    let reset = p.anew || inputs.reset || p.earlier.is_none() || turned;
    if p.anew || inputs.reset {
        tracing::info!(render = ?inputs.render, motion = ?inputs.vectors_size, scale = ?inputs.vectors_scale,
            inverted = inputs.depth_inverted, jittered = inputs.vectors_jittered, planes = ?inputs.planes,
            title_reset = inputs.reset, "frame generation input reset");
    }
    let mut feature = p.feature.clone().filter(|f| f.made_for == wanted && f.generator == generator);
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let mut history_only = false;
    let mut retired_mvfg_history: Option<Box<dyn std::any::Any + Send>> = None;
    let pic_slot = &pictures.slots[slot];
    let kept = &pic_slot.kept;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = step.as_secs_f32() * 1000.0;
    if host.has_dedicated_present_queue()
        && let Some(wait_pres) = slot_present_wait(&p.slot_present_fence, slot)
    {
        host.graphics_wait_fence(&p.present_fence, wait_pres);
    }
    let fg_zone = match generator {
        Generator::Mvfg => "layer: frame generation (MVFG)",
        Generator::Fsr => "layer: frame generation (FSR)",
        Generator::Dlss => "layer: frame generation (DLSS)",
    };
    let ran = p.run_tagged(host, fg_zone, |list| {
        if feature.is_none() {
            made = Some(make_feature(wanted, generator).map(Arc::new));
            feature = made.clone().flatten();
        }
        // SAFETY: an open list of ours; the title's textures, read where
        // the layouts they have hold a copy's read or bracketed to where
        // one does (`crate::barriers::bracket`); our pictures and copies in
        // their states of rest, which they are left in.
        unsafe {
            let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
            for plane in over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(kept.as_ref(), PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(kept.as_ref(), &shown.texture);
            for ((ours, _), plane) in pic_slot.over.iter().zip(over) {
                list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.CopyResource(ours, &plane.0.texture);
                list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
            }
            crate::barriers::record_textures(list, &unread);
            list.ResourceBarrier(&[transition(
                kept.as_ref(),
                D3D12_RESOURCE_STATE_COPY_DEST,
                PICTURE_REST,
            )]);
            if let Some(feature) = &feature {
                let to_write: Vec<_> = pic_slot
                    .generated
                    .iter()
                    .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                    .collect();
                list.ResourceBarrier(&to_write);
                match &feature.of {
                    Of::Fsr(context) => {
                        list.ResourceBarrier(&[transition(
                            kept.as_ref(),
                            PICTURE_REST,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        )]);
                        let [right, up, forward, position] = view.axes();
                        let frame = crate::fsrfg::Frame {
                            swap_chain,
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: kept.as_ref(),
                            output: &pic_slot.generated[0],
                            size,
                            format,
                            render: inputs.render,
                            jitter: inputs.jitter,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            fov: inputs.fov,
                            frame_ms,
                            reset,
                            position,
                            up,
                            right,
                            forward,
                        };
                        failure = context.generate(list, &frame).err();
                        list.ResourceBarrier(&[transition(
                            kept.as_ref(),
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            PICTURE_REST,
                        )]);
                    }
                    Of::Mvfg(context) => {
                        // Separate interface planes already bypass interpolation. A
                        // single-plane composite instead needs the pre-HUD copy.
                        let bare = hudless.as_ref().filter(|_| over.is_empty());
                        if let Some(bare) = bare {
                            list.ResourceBarrier(&[transition(
                                bare.as_ref(),
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            )]);
                        }
                        let (pic_ref, pic_hold, pic_rest) = match bare {
                            Some(b) => (
                                b.as_ref(),
                                Some(b.clone() as Arc<dyn std::any::Any + Send + Sync>),
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            ),
                            None => (
                                kept.as_ref(),
                                Some(kept.clone() as Arc<dyn std::any::Any + Send + Sync>),
                                PICTURE_REST,
                            ),
                        };
                        let frame = crate::mvfg::Frame {
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            inputs_hold: Some(inputs.copies.clone()),
                            picture: pic_ref,
                            picture_hold: pic_hold,
                            picture_rest: pic_rest,
                            outputs: &pic_slot.generated,
                            size,
                            format,
                            render: inputs.vectors_size,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            depth_inverted: inputs.depth_inverted,
                            reset,
                        };
                        match context.generate(list, &frame) {
                            Ok(result) => {
                                retired_mvfg_history = result.retired;
                                history_only = result.history_only;
                            }
                            Err(why) => failure = Some(why),
                        }
                        if let Some(bare) = bare {
                            if !history_only && failure.is_none() {
                                failure = crate::mvfg::interface_after_generate(
                                    list,
                                    kept.as_ref(),
                                    bare.as_ref(),
                                    &pic_slot.generated,
                                    size,
                                    format,
                                )
                                .err();
                            }
                            list.ResourceBarrier(&[transition(
                                bare.as_ref(),
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            )]);
                        }
                    }
                }
                let to_show: Vec<_> = pic_slot
                    .generated
                    .iter()
                    .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                    .collect();
                list.ResourceBarrier(&to_show);
            }
        }
    });
    // What the list names, until it has run (including any displaced MVFG history inputs read by this list).
    p.retire(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless, retired_mvfg_history)));
    // NR can release its output on the very next present. Its own fence
    // covers evaluation, while this list has a later, independent fence.
    if shown.rest().is_some() {
        p.retire(Box::new(shown.texture.clone()));
    }
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(generator, format_args!("a list of ours did not run"));
        SKIP_FAILED.fetch_add(1, Relaxed);
        return aside(presenting, failed);
    }
    let reflex_frame = reflex_present_frame(true, crate::reflex::presenting_frame());
    crate::tickhold::presented(reflex_frame, host.last_graphics_flight());
    if feature.is_none() || failure.is_some() {
        RESERVED_EACH.store(0, Relaxed);
        SKIP_FAILED.fetch_add(1, Relaxed);
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if p.failures >= FAILURES_TO_GIVE_UP {
                give_up(generator, format_args!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}"));
            }
        }
        if dedicated_mvfg {
            presenting = drain_async(presenting, host);
        }
        // The title's picture is in ours: shown from there, once.
        return presenting.as_mut().is_some_and(|p| p.real_only(host, slot, "generation failed"));
    }
    RESERVED_EACH.store(each, Relaxed);
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    PACING_RESETS.fetch_add(u64::from(reset), Relaxed);
    if turned {
        PACING_TURN_RESETS.fetch_add(1, Relaxed);
    }
    if dedicated_mvfg {
        if history_only {
            HISTORY_ONLY.fetch_add(1, Relaxed);
        } else {
            GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
        }
        crate::reflex::present_call_begin(reflex_frame);
        crate::reflex::present_call_end(reflex_frame);
        if reflex_frame != 0 {
            crate::tickhold::blocked(reflex_frame, 0);
        }
        let job = PacerJob {
            pictures,
            slot,
            each,
            gen_fence: p.sent,
            history_only,
            cpu_interval: p.cadence.interval.unwrap_or(step),
            swap_chain: p.swap_chain.clone(),
            window: p.window,
        };
        let wake = !p.pacer_busy && p.async_jobs.is_empty();
        p.async_jobs.push_back(job);
        drop(presenting);
        if wake {
            WAITING.notify_one();
        }
        return true;
    }
    if history_only {
        // F_SHOW_B resolves the current picture. Preserve the new history for the next pair.
        HISTORY_ONLY.fetch_add(1, Relaxed);
        OBSERVED.clear();
        return p.kept(host, slot, false, false);
    }
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    if !p.cadence.permit_with(Instant::now(), caught_up, relaxed) {
        DROPPED.fetch_add(u64::from(each), Relaxed);
        if caught_up {
            PACING_DROPPED_CATCHUP.fetch_add(u64::from(each), Relaxed);
        } else {
            PACING_DROPPED_PERMIT.fetch_add(u64::from(each), Relaxed);
        }
        return p.real_only(host, slot, if caught_up { "catch-up" } else { "spacing" });
    }
    let first = p.show(host, Shown::Generated { slot, index: 0 }, true, false);
    let previous = p.cadence.kept_due.filter(|_| p.cadence.paired);
    let interval = p.cadence.interval;
    let kept_due = if each == 1 {
        interval.and_then(|interval| {
            if relaxed {
                first.due_from_return(interval, previous)
            } else {
                first.due(interval, previous)
            }
        })
    } else {
        match (first, interval) {
            (Show::Called { entered, returned, hr: 0 }, Some(interval)) => {
                let anchor = if relaxed { returned } else { entered };
                let slice = interval / (each + 1);
                for i in 1..each {
                    p.waiting.push((anchor + slice * i, Shown::Generated { slot, index: i as usize }));
                }
                Some(anchor + slice * each)
            }
            _ => None,
        }
    };
    let Some(due) = kept_due else {
        p.waiting.clear();
        if matches!(first, Show::NotSubmitted) {
            SKIP_FAILED.fetch_add(1, Relaxed);
        }
        DROPPED.fetch_add(u64::from(each), Relaxed);
        p.cut();
        return match first {
            Show::Called { hr, .. } if hr > 0 => {
                // Occlusion and other statuses are ambiguous. Do not replay.
                UNDELIVERED.fetch_add(1, Relaxed);
                true
            }
            _ => p.real_only(host, slot, "generated picture rejected or unavailable"),
        };
    };
    if let Show::Called { returned, .. } = first {
        tracing::trace!(?due, ?returned, already_due = returned >= due, "kept deadline");
    }
    p.cadence.kept_due = Some(due);
    p.waiting.push((due, Shown::Kept(slot)));
    drop(presenting);
    WAITING.notify_one();
    true
}

/// DLSS, through Streamline: the frames generated to each of the title's
/// as last given to it (0: off); the camera of the last frame given to
/// DLSS-G; our lists (and the HUD-less picture) for the tags, which are not
/// shown by us and start no pacer.
static SL_EACH: AtomicU32 = AtomicU32::new(0);
static SL_EARLIER: Mutex<Option<SlHistory>> = Mutex::new(None);

struct SlHistory {
    view: View,
    formats: crate::streamline::DlssgFormats,
    at: Instant,
    usual: Option<Duration>,
}

// Adapted from larp-more-better v0.8.0 (b72e757d06, GPL-3.0-or-later).
// Either limit can break continuity. Reseed after a hitch so a sustained
// frame-rate change cannot keep tripping the old relative threshold.
fn history_gap(usual: &mut Option<Duration>, interval: Duration) -> bool {
    if interval > Duration::from_millis(100) || usual.is_some_and(|step| interval > step * 3) {
        *usual = None;
        return true;
    }
    if !interval.is_zero() {
        *usual = Some(usual.map_or(interval, |step| (step * 7 + interval) / 8));
    }
    false
}

static SL_SIDE: Mutex<Option<Presenting>> = Mutex::new(None);

// The presentation thread keeps the last eight valid Streamline counts, one
// per byte. F10 can read a single snapshot without another SDK call or lock.
static SL_PRESENTS: AtomicU64 = AtomicU64::new(0);

// Streamline reports the preceding present. Clear the old history on a
// reset and discard the reset present itself when its count arrives.
fn continuous_interval(skip_previous: &AtomicBool, reset: bool) -> bool {
    !skip_previous.swap(reset, Relaxed) && !reset
}

fn recent_presents(previous: u64, continuous: bool, state: Option<(u32, u32, u32)>) -> u64 {
    match state {
        Some((0, n @ 1..=255, _)) if continuous => (previous << 8) | u64::from(n),
        _ => 0,
    }
}

// A reset can discard the preceding present without invalidating the
// enabled feature. Only the SDK status determines its reserve.
fn streamline_reserve(active: u32, state: Option<(u32, u32, u32)>) -> u32 {
    if matches!(state, Some((0, _, _))) { active } else { 0 }
}

/// Takes in `state`, what Streamline says of the preceding present, with
/// `active` frames asked for to each of the title's. Only a `continuous`
/// reading that shows generated frames counts as generating.
fn note_streamline(active: u32, continuous: bool, state: Option<(u32, u32, u32)>) {
    RESERVED_EACH.store(streamline_reserve(active, state), Relaxed);
    let history = recent_presents(SL_PRESENTS.load(Relaxed), continuous, state);
    SL_PRESENTS.store(history, Relaxed);
    let presented = (history & 0xff) as u32;
    OBSERVED.shown(Backend::Dlss, presented.min(active + 1));
}

/// A pause invalidates the observed rate, but Streamline retains its resources.
/// Keep the last healthy reserve for the first frame back from a menu.
fn pause_streamline() {
    SL_PRESENTS.store(0, Relaxed);
    OBSERVED.clear();
}

fn forget_streamline() {
    RESERVED_EACH.store(0, Relaxed);
    pause_streamline();
}

/// Counts are generated frames. Streamline's observations include the real
/// frame too. None means the requested mode hasn't taken effect yet.
fn dlss_status(asked: u32, most: u32, recent: Option<u64>) -> String {
    let configured = asked.min(most) + 1;
    let mut said = match recent {
        None => "DLSS: taken at the title's next present.".to_owned(),
        Some(0) => format!("DLSS {configured}x configured, waiting for samples."),
        Some(history) => {
            let counts = history.to_ne_bytes();
            let samples = counts.iter().filter(|&&n| n != 0).count();
            let shown: u32 = counts.into_iter().map(u32::from).sum();
            let average = f64::from(shown) / samples as f64;
            format!("DLSS {configured}x configured, recent average {average:.1}x.")
        }
    };
    if asked > most {
        said.push_str(&format!(" {}x requested, cap {}x.", asked + 1, most + 1));
    }
    said
}

/// A paused frame keeps DLSS-G selected. Switching generators or disabling
/// generation ends its ownership, even if the last frame was paused.
fn retain_when_off(next: Option<Generator>) -> bool {
    next == Some(Generator::Dlss)
}

/// Leave DLSS-G and ask Streamline to release its resources.
fn streamline_off(next: Option<Generator>) {
    crate::streamline::dlssg(None, 1, retain_when_off(next));
    forget_streamline();
    SL_EACH.store(0, Relaxed);
    GENERATED_EACH.store(0, Relaxed);
    RUNNING.store(0, Relaxed);
    invalidate_inputs(true);
    *held(&SL_EARLIER) = None;
    tracing::info!("DLSS frame generation: off; the title's frames are presented as they are");
}

/// The HUD-less picture for Streamline where the title's picture is
/// stretched to the window: a render target of the window's size and
/// format, in [`PICTURE_REST`] between uses, made again when either changes.
fn sl_stretched(side: &mut Presenting, window: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
    let made = &mut side.stretched;
    if let Some((t, w, f)) = made.as_ref()
        && *w == window
        && *f == format.0
    {
        return Some(t.clone());
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(window[0]),
        Height: window[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let t = texture(&desc, PICTURE_REST)?;
    // The one made before may still be read by lists in flight.
    if let Some((old, _, _)) = made.replace((t.clone(), window, format.0)) {
        side.retire(Box::new(old));
    }
    Some(t)
}

// A field describes this frame's warp only. An unsuccessful warp can still
// have recorded GPU work, but its output must never reach either picture.
fn use_warped_picture(path: Option<crate::framewarp::WarpPath>, warped: bool, recorded: bool) -> bool {
    use crate::framewarp::WarpPath;
    warped && match path {
        Some(WarpPath::FrameGeneration) => true,
        Some(WarpPath::RotationField) => recorded,
        _ => false,
    }
}

/// The title presents a frame with DLSS chosen, `count` frames to be
/// generated to each. Its camera and inputs are given to Streamline
/// for the present the caller then makes as it always does (false: the
/// caller presents), which Streamline turns into the generated frames and
/// this one, each shown at its time. A frame without inputs (a menu, the
/// loading screen, one read back at once) has DLSS-G off for its present.
#[allow(clippy::too_many_arguments)]
fn streamline_frame(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
    count: u32,
) -> bool {
    let _zone = larp_tracy::zone!("frame generation: Streamline's inputs");
    if running() != Some(Generator::Dlss) {
        invalidate_inputs(true);
    }
    debug_assert_ne!(count, 0);
    let changed = count != SL_EACH.load(Relaxed);
    if changed {
        // A multiplier change can land while paused. Keep the last healthy
        // reserve until the SDK reports the new count or generation stops.
        pause_streamline();
        SL_EACH.store(count, Relaxed);
        GENERATED_EACH.store(count, Relaxed);
        RUNNING.store(Generator::Dlss.index() as u32 + 1, Relaxed);
        tracing::info!(
            generated_each = count,
            "DLSS frame generation: on, {count} generated to each frame of the title ({}x); Streamline presents \
             and paces",
            count + 1
        );
    }
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let inputs = take_submitted();
    let frame = crate::reflex::presenting_frame();
    let mut earlier = time_hitch(HITCH_FG_LOCK, || held(&SL_EARLIER));
    let mut side = time_hitch(HITCH_FG_LOCK, || held(&SL_SIDE));
    if let Some(p) = side.as_mut() {
        p.reap();
    }
    static SL_WAS_ON: AtomicBool = AtomicBool::new(false);
    let off = |earlier: &mut Option<SlHistory>, counter: &AtomicU64, reason: &'static str| {
        counter.fetch_add(1, Relaxed);
        pause_streamline();
        *earlier = None;
        if SL_WAS_ON.swap(false, Relaxed) {
            tracing::info!(reason, "DLSS frame generation: paused for frame");
        }
        crate::streamline::dlssg(None, count, retain_when_off(Some(Generator::Dlss)));
        false
    };
    let failed = |earlier: &mut Option<SlHistory>, reason| {
        RESERVED_EACH.store(0, Relaxed);
        off(earlier, &FAILED[Generator::Dlss.index()], reason)
    };
    if plain {
        return off(&mut earlier, &STEPPED_ASIDE, "plain");
    }
    let Some(inputs) = inputs else { return off(&mut earlier, &NO_INPUTS, "no_inputs") };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        return off(&mut earlier, &NO_CAMERA, "no_camera");
    };
    if frame == 0 {
        // No Reflex marker carries this present: its constants would
        // match none.
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!("DLSS frame generation: a present without a Reflex frame; such frames are not generated to (said once)");
        }
        return failed(&mut earlier, "no_reflex");
    }
    // Track window focus so Alt-Tabbing never permanently exhausts SL_STUCK_TRIES
    // and regaining focus immediately re-arms Streamline DLSS-G.
    let focused = focused_window(swap_chain);
    static WAS_FOCUSED: AtomicBool = AtomicBool::new(true);
    let focus_regained = focused && !WAS_FOCUSED.swap(true, Relaxed);
    if !focused {
        WAS_FOCUSED.store(false, Relaxed);
    }
    if focus_regained {
        *earlier = None;
    }
    let [right, up, forward, position] = view.axes();
    let scale = |v: f32| if !v.is_finite() || v == 0.0 { 1.0 } else { v };
    let mut constants = crate::streamline::Constants::default();
    constants.view_to_clip = single(&view.to_clip);
    constants.clip_to_view = single(&view.from_clip);
    // Both the copied and stretched HUD-less pictures use the swap-chain
    // format. The copy descriptions are ordered depth, then motion vectors.
    let [depth, vectors] = &inputs.copies.made_for;
    let formats = crate::streamline::normalize_dlssg_formats(format, vectors.Format, depth.Format);
    let at = Instant::now();
    let mut usual = None;
    let previous = earlier.as_ref().filter(|old| {
        if old.formats != formats || inputs.reset {
            return false;
        }
        usual = old.usual;
        !history_gap(&mut usual, at.saturating_duration_since(old.at))
    });
    let reset = view.set_history(&mut constants, previous.map(|old| &old.view), inputs.reset);
    constants.jitter = inputs.jitter;
    // Streamline wants the vectors normalised (a screen's width is 1): the
    // upscaler's scale (to pixels of the vectors' texture) over that size,
    // as Darner gives it.
    constants.mvec_scale = [
        scale(inputs.vectors_scale[0]) / inputs.vectors_size[0].max(1) as f32,
        scale(inputs.vectors_scale[1]) / inputs.vectors_size[1].max(1) as f32,
    ];
    constants.position = position;
    constants.up = up;
    constants.right = right;
    constants.forward = forward;
    constants.near = view.near;
    constants.far = view.far;
    constants.fov = view.fov;
    constants.aspect = view.aspect;
    constants.depth_inverted = u8::from(inputs.depth_inverted);
    constants.camera_motion_included = 1;
    constants.motion_vectors_3d = 0;
    constants.motion_vectors_jittered = u8::from(inputs.vectors_jittered);
    if !crate::streamline::set_constants(frame, &constants) {
        return failed(&mut earlier, "set_constants");
    }
    if side.is_none() {
        *side = Presenting::new(Generator::Dlss, host, swap_chain, (window, format));
    }
    let Some(p) = side.as_mut() else { return failed(&mut earlier, "presenting_new") };
    // The HUD-less colour, at the back buffer's size: the title's picture
    // before its interface planes and our panel go over it (a copy where it
    // has the window's size, drawn stretched where not). With it DLSS-G
    // leaves the interface and the panel out of what it moves.
    let hudless: Option<ID3D12Resource> = if size == window {
        p.pictures_for(size, format, 0, 2, &[]).map(|pictures| pictures.slots[0].kept.as_ref().clone())
    } else {
        sl_stretched(p, window, format)
    };
    let stretch = size != window;
    let has_ui_plane = !over.is_empty();
    let mut tagged = false;
    let mut warped_for_present: Option<ID3D12Resource> = None;
    let path = crate::framewarp::generation_path(has_ui_plane, p.field_refused);
    if crate::framewarp::active() {
        // Say why no warp is recorded under DLSS-G; a recorded one says its own.
        use crate::framewarp::{WarpState, note};
        if !has_ui_plane {
            note(WarpState::NoUiPlane);
        } else if hudless.is_some() && stretch {
            note(WarpState::Stretched);
        } else if path.is_none() {
            note(if p.field_refused { WarpState::FieldRefused } else { WarpState::BlockedByFg });
        }
    }
    let mut work = crate::framewarp::WarpWork::default();
    let mut field = p.warp_field.take();
    let mut field_recorded = false;
    let mut field_failed = false;
    let ran = p.run_tagged(host, "layer: frame generation (DLSS prep)", |list| {
        // SAFETY: an open list of ours; the title's picture read where its
        // layout holds a copy's read or bracketed to where one does; our
        // picture and input copies in their states of rest, left in them.
        unsafe {
            if let Some(kept) = &hudless {
                if stretch {
                    let (read, unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
                    crate::barriers::record_textures(list, &read);
                    list.ResourceBarrier(&[transition(kept, PICTURE_REST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                    crate::planes::record(host, list, kept, window, format, &shown.texture, format, crate::planes::Layer::Scene);
                    list.ResourceBarrier(&[transition(kept, D3D12_RESOURCE_STATE_RENDER_TARGET, PICTURE_REST)]);
                    crate::barriers::record_textures(list, &unread);
                } else {
                    let target = path.and_then(|path| {
                        let fw_in = crate::framewarp::WarpFrameInputs {
                            depth: inputs.copies.depth.clone(),
                            depth_size: inputs.render,
                            depth_inverted: inputs.depth_inverted,
                            reset,
                            view,
                            consumed: inputs.consumed,
                        };
                        crate::framewarp::record_warp(
                            host,
                            list,
                            shown,
                            window,
                            format,
                            &fw_in,
                            path,
                            &mut work,
                        )
                    });
                    // After the first warp explicitly write a zero field on
                    // still frames. Never recycle the preceding rotation.
                    if path == Some(crate::framewarp::WarpPath::RotationField) && (target.is_some() || field.is_some()) {
                        match crate::framewarp::field::Field::ensure(&mut field, &host.device, window) {
                            Ok(()) => {
                                field_recorded = field.as_ref().is_some_and(|f| {
                                    f.record(list, &view, &target.unwrap_or(view), constants.mvec_scale)
                                });
                                field_failed = !field_recorded;
                            }
                            Err(error) => {
                                tracing::warn!(%error, "frame warp: could not create the DLSS-G distortion field");
                                field_failed = true;
                            }
                        }
                    }
                    let fw_src = work.output.as_ref().filter(|_| use_warped_picture(path, target.is_some(), field_recorded));
                    let (read, unread) = if fw_src.is_none() {
                        crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE)
                    } else {
                        Default::default()
                    };
                    crate::barriers::record_textures(list, &read);
                    list.ResourceBarrier(&[transition(kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    list.CopyResource(kept, fw_src.unwrap_or(&shown.texture));
                    list.ResourceBarrier(&[transition(kept, D3D12_RESOURCE_STATE_COPY_DEST, PICTURE_REST)]);
                    crate::barriers::record_textures(list, &unread);
                    if fw_src.is_some() {
                        warped_for_present = Some(kept.clone());
                    }
                }
            }
        }
        let extent = |w: u32, h: u32| crate::streamline::Extent { top: 0, left: 0, width: w, height: h };
        tagged = crate::streamline::tag(
            frame,
            list,
            crate::streamline::Tag {
                texture: &inputs.copies.depth,
                state: INPUT_REST.0 as u32,
                extent: extent(inputs.render[0], inputs.render[1]),
            },
            crate::streamline::Tag {
                texture: &inputs.copies.vectors,
                state: INPUT_REST.0 as u32,
                extent: extent(inputs.vectors_size[0], inputs.vectors_size[1]),
            },
            hudless.as_ref().map(|kept| crate::streamline::Tag {
                texture: kept,
                state: PICTURE_REST.0 as u32,
                extent: extent(window[0], window[1]),
            }),
            field.as_ref().filter(|_| field_recorded).map(|f| crate::streamline::Tag {
                texture: &f.texture,
                state: crate::framewarp::field::REST.0 as u32,
                extent: extent(f.size[0], f.size[1]),
            }),
        );
    });
    work.bind_private(&p.fence, p.sent, ran);
    let has_hudless = hudless.is_some();
    p.retire(Box::new((hudless, inputs.copies.clone())));
    // NR can release its output on the very next present. Its own fence
    // covers evaluation, while this list has a later, independent fence.
    if shown.rest().is_some() {
        p.retire(Box::new(shown.texture.clone()));
    }
    if work.output.is_some() || field_recorded {
        p.retire(Box::new((work, field.as_ref().filter(|_| field_recorded).cloned())));
    }
    if field_failed || (field_recorded && !tagged) {
        p.field_refused = true;
        crate::framewarp::note(crate::framewarp::WarpState::FieldRefused);
        tracing::warn!("frame warp: distortion field unavailable, leaving DLSS-G unwarped until resize");
    } else if crate::framewarp::active() {
        p.warp_field = field;
    }
    if !ran || !tagged {
        *held(&SL_WARPED) = None;
        return failed(&mut earlier, "tag_failed");
    }
    *held(&SL_WARPED) = warped_for_present;
    static REARM_GRACE: AtomicU32 = AtomicU32::new(0);
    const POST_REARM_GRACE: u32 = 5;
    static SKIP_PREVIOUS: AtomicBool = AtomicBool::new(false);
    let continuous = continuous_interval(&SKIP_PREVIOUS, reset);
    let rearm = |requested, grace| {
        pause_streamline();
        SKIP_PREVIOUS.store(true, Relaxed);
        let result = crate::streamline::dlssg_rearm(requested);
        if let Some(actual) = result {
            SL_EACH.store(actual, Relaxed);
            GENERATED_EACH.store(actual, Relaxed);
        } else {
            RESERVED_EACH.store(0, Relaxed);
        }
        // Only allow estimated presentations after a successful off call.
        REARM_GRACE.store(if result.is_some() { grace } else { 0 }, Relaxed);
        result
    };
    let active_count = if focus_regained {
        let Some(rearmed) = rearm(count, POST_REARM_GRACE) else {
            // Focus recovery already cleared the previous view and tried Off.
            // Do not send a second slDLSSGSetOptions on this frame (#227).
            FAILED[Generator::Dlss.index()].fetch_add(1, Relaxed);
            SL_WAS_ON.store(false, Relaxed);
            tracing::warn!(
                requested = count,
                "DLSS frame generation: window focus regained; re-arm failed, will retry on the next eligible present"
            );
            return false;
        };
        tracing::info!(
            generated_each = rearmed,
            "DLSS frame generation: window focus regained; DLSS-G re-enable scheduled"
        );
        rearmed
    } else {
        let Some(active) = crate::streamline::dlssg(Some(formats), count, true) else {
            return failed(&mut earlier, "dlssg_on_failed");
        };
        active
    };
    SL_WAS_ON.store(true, Relaxed);
    if active_count != count {
        SL_EACH.store(active_count, Relaxed);
        GENERATED_EACH.store(active_count, Relaxed);
    }
    let continuous = continuous && focused && !changed && active_count == count;
    *earlier = Some(SlHistory { view, formats, at, usual });
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[Generator::Dlss.index()].fetch_add(u64::from(active_count), Relaxed);
    // How DLSS-G stands (as of the last present), each frame: a change of
    // status is said at once, the rest every ten seconds or so. As Darner
    // does: on, asked for 2 or more, yet showing one frame a present for
    // SL_STUCK_AFTER presents in a row, it is switched off (on again at the
    // next frame), at most SL_STUCK_TRIES times until it shows more again.
    let state = crate::streamline::dlssg_state();
    // This reading covers the preceding interval. Exclude transitions and
    // record it before F9 applies its post-rearm grace estimate.
    note_streamline(active_count, continuous, state);
    let (status, presented) = if let Some((status, presented, most)) = state {
        // The panel's shown rate (F9) counts only the frames Streamline actually
        // generated. Allow a brief post-rearm grace window (5 presents) so
        // Alt-Tab recovery does not flicker to 1x, but never fabricate generated
        // frames when DLSS-G has genuinely stopped (#157) or when the preceding
        // swap-chain Present was not accepted (e.g. DXGI_STATUS_OCCLUDED).
        let grace = REARM_GRACE.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(1))).unwrap_or(0);
        if presented >= 2 {
            REARM_GRACE.store(0, Relaxed);
        }
        let extra = shown_extra(
            crate::host::last_present_accepted(),
            status,
            presented,
            focused,
            grace,
            active_count,
        );
        crate::overlay::perf::presented_more(u64::from(extra));
        // What the menu offers and a count asked for is held to (monotonic: a
        // transient 1 on resume never downgrades an offered 4x).
        raise_most(&DLSS_MOST, most);
        if presented >= 2 {
            DLSS_MOST_SETTLED.store(true, Relaxed);
        }
        static STATUS: AtomicU32 = AtomicU32::new(0);
        if STATUS.swap(status, Relaxed) != status {
            tracing::warn!(
                status = format_args!("{status:#x}"),
                "DLSS frame generation: DLSS-G status changed (0 fine; bits: 1 resolution too low, \
                 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 GetCurrentBackBufferIndex not called)"
            );
        }
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        let mut last = held(&LAST);
        if last.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) {
            *last = Some(Instant::now());
            tracing::info!(
                status = format_args!("{status:#x}"),
                presented_each = presented,
                most_generated = most,
                hudless = has_hudless,
                "DLSS frame generation: running"
            );
        }
        (status, presented)
    } else {
        // Issue #205: persistent slDLSSGGetState failures must still feed stuck-FG recovery
        // rather than silently bypassing it.
        (u32::MAX, 1)
    };
    static STUCK: AtomicU32 = AtomicU32::new(0);
    static TRIES: AtomicU32 = AtomicU32::new(0);
    static LAST_RETRY: Mutex<Option<Instant>> = Mutex::new(None);
    const SL_STUCK_AFTER: u32 = 90;
    const SL_STUCK_TRIES: u32 = 3;
    const SL_RETRY_COOLDOWN: Duration = Duration::from_secs(15);
    if focus_regained || presented >= 2 {
        STUCK.store(0, Relaxed);
        TRIES.store(0, Relaxed);
        *held(&LAST_RETRY) = None;
    } else if !focused {
        // While Alt-Tabbed / unfocused, DWM pauses DLSS-G frame pacing;
        // never burn retry attempts while unfocused.
        STUCK.store(0, Relaxed);
    } else if TRIES.load(Relaxed) < SL_STUCK_TRIES {
        let stuck = STUCK.fetch_add(1, Relaxed) + 1;
        if stuck >= SL_STUCK_AFTER {
            STUCK.store(0, Relaxed);
            let tries = TRIES.fetch_add(1, Relaxed) + 1;
            *held(&LAST_RETRY) = Some(Instant::now());
            // During stuck retries keep reporting only observed presentations.
            let outcome = if rearm(active_count, 0).is_some() {
                "DLSS-G re-enable scheduled"
            } else {
                "DLSS-G re-arm failed"
            };
            tracing::warn!(
                presents = SL_STUCK_AFTER,
                tries,
                state_ok = state.is_some(),
                status = format_args!("{status:#x}"),
                "DLSS frame generation: showed one frame per present; {outcome}"
            );
        }
    } else {
        // Issue #67 / #205: 30-fps pause/map screens or transient SDK errors can exhaust
        // SL_STUCK_TRIES while the window stays focused. After a cooldown, re-arm automatically
        // so gameplay recovers FG without needing an Alt-Tab cycle.
        let ready_to_rearm = held(&LAST_RETRY).is_some_and(|t| t.elapsed() >= SL_RETRY_COOLDOWN);
        if ready_to_rearm {
            STUCK.store(0, Relaxed);
            TRIES.store(0, Relaxed);
            *held(&LAST_RETRY) = Some(Instant::now());
            *earlier = None;
            match rearm(active_count, POST_REARM_GRACE) {
                Some(rearmed) => tracing::info!(
                    generated_each = rearmed,
                    state_ok = state.is_some(),
                    status = format_args!("{status:#x}"),
                    "DLSS frame generation: cooldown elapsed after stuck retries; DLSS-G re-enable scheduled"
                ),
                None => tracing::warn!(
                    requested = active_count,
                    state_ok = state.is_some(),
                    status = format_args!("{status:#x}"),
                    "DLSS frame generation: cooldown re-arm failed; Streamline unavailable or refused slDLSSGSetOptions"
                ),
            }
        }
    }
    false
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() {
    // Host presenter -> PRESENTING (exclude pacer) -> SL_SIDE. Neither
    // sent value may move until the two-owner transaction is committed.
    {
        let mut fsr = drain_async_guard(held(&PRESENTING));
        let mut dlss = held(&SL_SIDE);
        let owners = [fsr.as_ref(), dlss.as_ref()];
        let sent = owners.map(|p| p.map_or(0, |p| p.sent));
        let present_sent = fsr.as_ref().map_or(0, |p| p.present_sent);
        let start = Instant::now();
        let deadline = start.checked_add(Duration::from_secs(2)).unwrap_or(start);
        let done = match preflight(sent, deadline, Instant::now,
            || owners.map(|p| p.map_or(0, Presenting::observe)), std::thread::sleep) {
            Ok(done) => done,
            Err(ResizeError::Removed(i)) => crate::host::fail_hr(DXGI_ERROR_DEVICE_REMOVED, format_args!(
                "{} resize: device removed, sent {}, observed {}", ["FSR", "DLSS"][i], sent[i], u64::MAX)),
            Err(ResizeError::TimedOut(values)) => crate::host::fail(format_args!(
                "frame generation resize timed out after 2 s: FSR/DLSS sent {sent:?}, observed {values:?}")),
        };
        if present_sent != 0 {
            let p_done = preflight(
                [present_sent, 0],
                deadline,
                Instant::now,
                || [fsr.as_ref().map_or(0, Presenting::observe_present), 0],
                std::thread::sleep,
            );
            if let Err(ResizeError::Removed(_)) = p_done {
                crate::host::fail_hr(
                    DXGI_ERROR_DEVICE_REMOVED,
                    format_args!("MVFG present resize: device removed, sent {present_sent}"),
                );
            } else if let Err(ResizeError::TimedOut(values)) = p_done {
                crate::host::fail(format_args!(
                    "MVFG present resize timed out after 2 s: sent {present_sent}, observed {}",
                    values[0]
                ));
            }
        }
        // The host settled its own copy lists before entering this hook.
        crate::framewarp::discard_timing();
        if let Some(p) = fsr.as_mut() { p.resize_ready(done[0]); }
        if let Some(p) = dlss.as_mut() { p.resize_ready(done[1]); }
    }
    *held(&SL_WARPED) = None;
    *held(&SL_EARLIER) = None;
    // Clear observed rates for all generators, including XeSS, while keeping
    // the last healthy reserve across the resize.
    pause_streamline();
    crate::framewarp::clear_field_refused();
    if crate::streamline::active() && SL_EACH.load(Relaxed) != 0 {
        crate::streamline::resizing();
    }
}

const DEFAULT_FG_SPIN_US: u64 = 750;
const MAX_FG_SPIN_US: u64 = 3000;

fn parse_fg_spin_us(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_FG_SPIN_US, |us| us.min(MAX_FG_SPIN_US))
}

fn fg_spin_margin() -> Duration {
    static MARGIN: OnceLock<Duration> = OnceLock::new();
    *MARGIN.get_or_init(|| {
        let raw = std::env::var("LARP_FG_SPIN_US").ok();
        let us = parse_fg_spin_us(raw.as_deref());
        if raw.is_some() {
            tracing::info!(spin_us = us, "frame generation pacer: spin tail configured (LARP_FG_SPIN_US)");
        }
        Duration::from_micros(us)
    })
}

// The single process-lifetime worker parks on WAITING while idle. A title
// catch-up or resize can also invalidate a timed wait while it is unlocked.
static PACER_TIMER: OnceLock<Option<PacerTimer>> = OnceLock::new();

fn wake_pacer() {
    if let Some(Some(timer)) = PACER_TIMER.get() {
        timer.wake();
    }
    WAITING.notify_one();
}

struct PacerTimer {
    timer: OwnedHandle,
    wake: OwnedHandle,
}

impl PacerTimer {
    fn new() -> Option<Self> {
        use windows_sys::Win32::System::Threading::*;
        // SAFETY: unnamed auto-reset objects, each fresh handle owned once.
        unsafe {
            let raw = CreateWaitableTimerExW(
                std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_MODIFY_STATE | SYNCHRONIZATION_SYNCHRONIZE,
            );
            if raw.is_null() { return None; }
            let timer = OwnedHandle::from_raw_handle(raw);
            let raw = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            if raw.is_null() { return None; }
            Some(Self { timer, wake: OwnedHandle::from_raw_handle(raw) })
        }
    }

    fn wake(&self) {
        // SAFETY: the owned event stays live for the call. Auto-reset also
        // covers a wake between dropping PRESENTING and entering the wait.
        unsafe { windows_sys::Win32::System::Threading::SetEvent(self.wake.as_raw_handle()) };
    }

    // Return to the locked predicate on either signal. On failure fall back
    // to the condition variable, including a guard against a stalled timer.
    fn wait_until(&self, at: Instant) -> bool {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::{SetWaitableTimer, WaitForMultipleObjects};
        let handles = [self.timer.as_raw_handle(), self.wake.as_raw_handle()];
        let left = at.saturating_duration_since(Instant::now());
        if left.is_zero() { return true; }
        let ticks = -(left.as_nanos().div_ceil(100) as i64);
        let timeout = left.as_millis() as u32 + 50;
        // SAFETY: deadlines are bounded by the 100 ms cadence cutoff. Both
        // handles outlive the synchronous wait and only the pacer arms it.
        unsafe {
            if SetWaitableTimer(handles[0], &ticks, 0, None, std::ptr::null(), 0) == 0 {
                return false;
            }
            let result = WaitForMultipleObjects(2, handles.as_ptr(), 0, timeout);
            result == WAIT_OBJECT_0 || result == WAIT_OBJECT_0 + 1
        }
    }
    fn wait_fence(&self, fence: &ID3D12Fence, target: u64, fence_ev: std::os::windows::raw::HANDLE, timeout_ms: u32) -> bool {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::WaitForMultipleObjects;
        // SAFETY: live fence and event handles owned by `pacer`.
        unsafe {
            let done = fence.GetCompletedValue();
            if done >= target || done == u64::MAX {
                return true;
            }
            if fence.SetEventOnCompletion(target, windows::Win32::Foundation::HANDLE(fence_ev)).is_err() {
                return false;
            }
            let handles = [fence_ev, self.wake.as_raw_handle()];
            let result = WaitForMultipleObjects(2, handles.as_ptr(), 0, timeout_ms);
            result == WAIT_OBJECT_0 || result == WAIT_OBJECT_0 + 1
        }
    }
}

fn update_gpu_period(
    last_done: &mut Option<Instant>,
    period: &mut Option<Duration>,
    now: Instant,
    fallback: Duration,
) -> Duration {
    let clamped_fallback = fallback.clamp(Duration::from_millis(4), Duration::from_millis(120));
    match last_done.replace(now) {
        Some(prev) => {
            let raw = now.saturating_duration_since(prev);
            if raw > Duration::from_millis(500) {
                *period = None;
                clamped_fallback
            } else {
                let sample = raw.clamp(Duration::from_millis(4), Duration::from_millis(120));
                let smoothed = period.map_or(sample, |p| (p * 3 + sample) / 4);
                *period = Some(smoothed);
                smoothed
            }
        }
        None => {
            *period = Some(clamped_fallback);
            clamped_fallback
        }
    }
}

fn paced_slice(period: Duration, each: u32, ready_backlog: usize) -> Duration {
    let base = period / (each + 1);
    if ready_backlog == 0 {
        base
    } else if ready_backlog == 1 {
        let floor = Duration::from_millis(10).min(base);
        (base * 3 / 4).max(floor)
    } else {
        let floor = Duration::from_millis(6).min(base);
        (base / 2).max(floor)
    }
}

fn await_fence_unlocked(
    fence: &ID3D12Fence,
    target: u64,
    epoch: u64,
    timer: Option<&PacerTimer>,
    fence_ev: Option<std::os::windows::raw::HANDLE>,
    timeout: Duration,
) -> Option<Instant> {
    let deadline = Instant::now() + timeout;
    loop {
        // SAFETY: live fence cloned before releasing `PRESENTING`.
        let done = unsafe { fence.GetCompletedValue() };
        if done == u64::MAX {
            return None;
        }
        if done >= target {
            return Some(Instant::now());
        }
        if held(&PRESENTING).as_ref().is_none_or(|p| p.async_epoch != epoch) {
            return None;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        let step_ms = left.as_millis().clamp(1, 50) as u32;
        if let (Some(clock), Some(ev)) = (timer, fence_ev) {
            if !clock.wait_fence(fence, target, ev, step_ms) {
                std::thread::sleep(Duration::from_millis(1));
            }
        } else {
            wait_fence_bounded(fence, target);
        }
    }
}

fn sleep_until_paced(
    at: Instant,
    epoch: u64,
    timer: &mut Option<&PacerTimer>,
    spin: Duration,
) -> bool {
    loop {
        let now = Instant::now();
        if now >= at {
            return held(&PRESENTING).as_ref().is_some_and(|p| p.async_epoch == epoch);
        }
        if held(&PRESENTING).as_ref().is_none_or(|p| p.async_epoch != epoch) {
            return false;
        }
        let sleep = (at - now).saturating_sub(spin);
        if sleep.is_zero() {
            while Instant::now() < at {
                std::hint::spin_loop();
            }
            return held(&PRESENTING).as_ref().is_some_and(|p| p.async_epoch == epoch);
        }
        if let Some(clock) = *timer {
            if !clock.wait_until(now + sleep) {
                *timer = None;
            }
        } else {
            std::thread::sleep(sleep.min(Duration::from_millis(4)));
        }
    }
}

fn drive_async_job(
    host: &Host,
    timer: &mut Option<&PacerTimer>,
    spin: Duration,
    fence_ev: Option<std::os::windows::raw::HANDLE>,
    gfx_fence: ID3D12Fence,
    epoch: u64,
    job: PacerJob,
) {
    let Some(t_gpu_done) = await_fence_unlocked(
        &gfx_fence,
        job.gen_fence,
        epoch,
        *timer,
        fence_ev,
        Duration::from_secs(2),
    ) else {
        return;
    };

    let (gpu_period, ready_backlog) = {
        let mut guard = held(&PRESENTING);
        let Some(p) = guard.as_mut().filter(|p| p.async_epoch == epoch) else {
            return;
        };
        let period = update_gpu_period(&mut p.gpu_last_done, &mut p.gpu_period, t_gpu_done, job.cpu_interval);
        PACING_INTERVAL_US.store(period.as_micros() as u64, Relaxed);
        // SAFETY: live graphics fence.
        let completed_gfx = unsafe { gfx_fence.GetCompletedValue() };
        let ready = if completed_gfx == u64::MAX {
            0
        } else {
            p.async_jobs.iter().filter(|j| j.gen_fence <= completed_gfx).count()
        };
        (period, ready)
    };

    let present_step = |shown: Shown, is_kept: bool, cur_timer: Option<&PacerTimer>| -> Option<(Instant, i32)> {
        let submit_t0 = Instant::now();
        let (show, signal) = {
            let mut guard = held(&PRESENTING);
            let p = guard.as_mut().filter(|p| p.async_epoch == epoch)?;
            p.show_async_picture(host, &job.pictures, &job.swap_chain, job.window, shown)
        };
        let hr = match show {
            Show::Called { hr, .. } => hr,
            Show::NotSubmitted => {
                SKIP_FAILED.fetch_add(1, Relaxed);
                if !is_kept {
                    DROPPED.fetch_add(1, Relaxed);
                } else {
                    UNDELIVERED.fetch_add(1, Relaxed);
                }
                OBSERVED.clear();
                return None;
            }
        };
        let t_flip = if let Some((pres_fence, pres_val)) = signal {
            let done_at = await_fence_unlocked(
                &pres_fence,
                pres_val,
                epoch,
                cur_timer,
                fence_ev,
                Duration::from_millis(500),
            )?;
            note_present_exec_us(done_at.saturating_duration_since(submit_t0).as_micros() as u64);
            done_at
        } else {
            Instant::now()
        };
        if hr == 0 {
            let mut guard = held(&PRESENTING);
            if let Some(p) = guard.as_mut().filter(|p| p.async_epoch == epoch) {
                if let Some(prev) = p.last_gpu_flip.replace(t_flip) {
                    GPU_GAP_BINS[gap_bin(t_flip.saturating_duration_since(prev).as_micros())].fetch_add(1, Relaxed);
                }
                if is_kept {
                    p.kept_failures = 0;
                }
            }
        } else if is_kept {
            let mut guard = held(&PRESENTING);
            if let Some(p) = guard.as_mut() {
                p.kept_failures = if hr < 0 { p.kept_failures.saturating_add(1) } else { 0 };
                if p.kept_failures >= FAILURES_TO_GIVE_UP {
                    give_up(p.owner, format_args!("repeated async real Present failures ({hr})"));
                }
                p.cut();
            }
            UNDELIVERED.fetch_add(1, Relaxed);
        }
        Some((t_flip, hr))
    };

    if job.history_only {
        OBSERVED.clear();
        let _ = present_step(Shown::Kept(job.slot), true, *timer);
        return;
    }

    let slice = paced_slice(gpu_period, job.each, ready_backlog);
    for idx in 0..job.each as usize {
        let Some((t_flip, hr)) = present_step(Shown::Generated { slot: job.slot, index: idx }, false, *timer) else {
            // Generated picture could not be submitted; still deliver the real frame if epoch holds.
            let _ = present_step(Shown::Kept(job.slot), true, *timer);
            return;
        };
        if hr > 0 {
            // Occluded or ambiguous status: do not replay the real frame.
            OBSERVED.clear();
            UNDELIVERED.fetch_add(1, Relaxed);
            return;
        }
        if hr < 0 {
            DROPPED.fetch_add(u64::from(job.each) - idx as u64, Relaxed);
            OBSERVED.clear();
            let _ = present_step(Shown::Kept(job.slot), true, *timer);
            return;
        }
        if !sleep_until_paced(t_flip + slice, epoch, timer, spin) {
            return;
        }
    }
    let _ = present_step(Shown::Kept(job.slot), true, *timer);
}

/// The thread that shows the pictures that wait, each at its time.
fn pacer(host: &'static Host) {
    crate::host::frame_thread();
    // SAFETY: only adjust this worker's priority.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    }
    let mut timer = PACER_TIMER.get_or_init(PacerTimer::new).as_ref();
    let fence_ev = {
        // SAFETY: unnamed auto-reset event owned for the lifetime of the pacer thread.
        let raw = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        (!raw.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(raw) })
    };
    let fence_ev_raw = fence_ev.as_ref().map(AsRawHandle::as_raw_handle);
    let spin = fg_spin_margin();
    let mut presenting = held(&PRESENTING);
    loop {
        if let Some(p) = presenting.as_mut()
            && let Some(job) = p.async_jobs.pop_front()
        {
            p.active_slot = Some((Arc::as_ptr(&job.pictures) as usize, job.slot));
            p.pacer_busy = true;
            let gfx_fence = p.fence.clone();
            let epoch = p.async_epoch;
            drop(presenting);
            drive_async_job(host, &mut timer, spin, fence_ev_raw, gfx_fence, epoch, job);
            presenting = held(&PRESENTING);
            if let Some(p) = presenting.as_mut() {
                p.reap_present();
                p.active_slot = None;
                p.pacer_busy = false;
            }
            PACER_IDLE.notify_all();
            continue;
        }
        let Some((at, _)) = presenting.as_ref().and_then(|p| p.waiting.first().copied()) else {
            presenting = WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        let now = Instant::now();
        if now < at {
            let sleep = (at - now).saturating_sub(spin);
            if sleep.is_zero() {
                // Instant uses QPC on Windows. Never spin with the owner lock.
                drop(presenting);
                while Instant::now() < at {
                    std::hint::spin_loop();
                }
            } else if let Some(clock) = timer {
                drop(presenting);
                if !clock.wait_until(now + sleep) {
                    timer = None;
                }
            } else {
                presenting = WAITING.wait_timeout(presenting, sleep).unwrap_or_else(|e| e.into_inner()).0;
                continue;
            }
            presenting = held(&PRESENTING);
            continue;
        }
        if let Some(p) = presenting.as_mut() {
            if p.waiting.is_empty() {
                continue;
            }
            let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
            p.reap();
            let (due, kind) = p.waiting.remove(0);
            match kind {
                Shown::Generated { slot, index } => {
                    tracing::trace!(?due, slot, index, late_us = (now - due).as_micros() as u64, "worker generated picture");
                    if matches!(p.show(host, Shown::Generated { slot, index }, false, true), Show::NotSubmitted) {
                        SKIP_FAILED.fetch_add(1, Relaxed);
                        DROPPED.fetch_add(1, Relaxed);
                    }
                }
                Shown::Kept(slot) => {
                    tracing::trace!(?due, late_us = (now - due).as_micros() as u64, "worker kept picture");
                    p.kept(host, slot, true, true);
                }
            }
        }
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// inactive owners remain visible until their outstanding work drains.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    // Telemetry observes only. Never poll fences or wait behind a presenter.
    let outstanding = |side: &Mutex<Option<Presenting>>| {
        side.try_lock().ok().map(|p| p.as_ref().map_or(0, |p| p.retiring.len()))
    };
    let fsr_holds = outstanding(&PRESENTING);
    let dlss_holds = outstanding(&SL_SIDE);
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0
        && fsr_holds == Some(0) && dlss_holds == Some(0)
        && [&ATTEMPTS, &CANCELED, &UNDELIVERED].iter().all(|n| n.load(Relaxed) == 0)
    {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg] = Generator::BOTH.map(|g| g.index());
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(?fsr_holds, ?dlss_holds, attempts = take(&ATTEMPTS), successes = presented,
        generated_successes = take(&GENERATED_PRESENTED), statuses = take(&STATUS),
        errors = take(&ERRORS), resize_canceled = take(&CANCELED), undelivered = take(&UNDELIVERED),
        "FSR/MVFG presentation outcomes");
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS, {:.1} by FSR and {:.1} by \
         MVFG, {:.1} presented by it, {:.1} of the title's frames; per frame of the title {:.2} input \
         copies, {:.2} presented as they are for no submitted dispatch, {:.2} for no camera, {:.2} read \
         back at once, {:.2} failed with DLSS, {:.2} with FSR and {:.2} with MVFG (generation, feature \
         or list), {:.2} resets, {:.2} of its own pictures shown late (the next frame was there), {:.2} \
         generated pictures let go; {} inputs of lists never submitted; since the start {} FSR/MVFG \
         contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(take(&GENERATED[mvfg])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&FAILED[mvfg]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES.load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_pausing_dlss_keeps_streamline_resources() {
        use super::{Generator, retain_when_off};
        assert!(retain_when_off(Some(Generator::Dlss)));
        assert!(!retain_when_off(Some(Generator::Fsr)));
        assert!(!retain_when_off(None));
    }

    use super::{
        Arc, AtomicBool, AtomicU64, COPY_SLOTS, CopySlot, Relaxed, continuous_interval, copy_slot, dlss_status, recent_presents,
        take_old,
    };

    #[test]
    fn stopped_dlss_lists_wait_for_the_last_signal() {
        use super::{completion, take_stopped_lists};
        let mut lists = vec![Arc::new(1), Arc::new(2)];
        let refs = [Arc::downgrade(&lists[0]), Arc::downgrade(&lists[1])];
        for value in [0, 1, u64::MAX] {
            assert!(completion(value).and_then(|done| take_stopped_lists(done, 2, &mut lists)).is_none());
            assert_eq!(lists.len(), 2);
        }
        let detached = take_stopped_lists(completion(2).unwrap(), 2, &mut lists).unwrap();
        assert!(lists.is_empty());
        assert!(refs.iter().all(|r| r.upgrade().is_some()));
        drop(detached);
        assert!(refs.iter().all(|r| r.upgrade().is_none()));
    }

    #[test]
    fn resize_requires_both_owners_before_any_commit() {
        use super::{Finished, ResizeError, preflight, retire_completed};
        use std::time::{Instant, Duration};
        let now = Instant::now();
        for (sent, seen, error) in [
            ([7, 7], [7, 6], ResizeError::TimedOut([7, 6])),
            ([7, 7], [6, 7], ResizeError::TimedOut([6, 7])),
            ([7, 7], [u64::MAX, 6], ResizeError::Removed(0)),
            ([7, 7], [7, u64::MAX], ResizeError::Removed(1)),
            ([0, 0], [u64::MAX, 0], ResizeError::Removed(0)),
            ([0, 7], [0, 6], ResizeError::TimedOut([0, 6])),
            ([7, 0], [6, 0], ResizeError::TimedOut([6, 0])),
        ] {
            let mut holds = vec![(7, Arc::new(7))];
            let weak = Arc::downgrade(&holds[0].1);
            let mut commit = |done: [Finished; 2]| retire_completed(&mut holds, done[0]);
            let first = preflight(sent, now, || now, || seen, |_| panic!()).map(&mut commit);
            assert_eq!(first, Err(error));
            assert!(weak.upgrade().is_some());
            preflight(sent, now, || now, || [7, 8], |_| panic!()).map(commit).unwrap();
            assert!(weak.upgrade().is_none());
        }
        for sent in [[0, 0], [0, 7], [7, 0], [7, 7]] {
            assert_eq!(preflight(sent, now, || now, || sent, |_| panic!()), Ok(sent.map(Finished)));
        }
        let t = std::cell::Cell::new(now);
        let deadline = now + Duration::from_micros(250);
        let mut sleeps = Vec::new();
        let done = preflight([7, 7], deadline, || t.get(),
            || [7, if t.get() == deadline { 7 } else { 6 }],
            |d| { sleeps.push(d.as_micros()); t.set(t.get() + d); });
        assert_eq!(sleeps, [200, 50]);
        assert_eq!(done, Ok([Finished(7); 2]));
    }

    #[test]
    fn stopped_lists_drain_once_before_nonblocking_pool_trim() {
        use super::{completion, next_signal, retire_completed, trim_copies, Relaxed};
        use std::sync::Mutex;
        let retry = AtomicBool::new(true);
        let pair = Arc::new(7);
        let pool = Mutex::new(vec![pair.clone()]);
        let mut retiring = vec![(7, pair.clone())];
        let weak = Arc::downgrade(&pair);
        for value in [6, 6, u64::MAX, 7, 7, 8] {
            if let Some(done) = completion(value) {
                retire_completed(&mut retiring, done);
                assert_eq!(done.0 >= 7, retiring.is_empty());
            } else {
                assert_eq!(retiring.len(), 1);
            }
            trim_copies(&pool, &retry, || true);
            assert!(retry.load(Relaxed));
        }
        drop(pair);
        let guard = pool.lock().unwrap();
        trim_copies(&pool, &retry, || panic!());
        assert!(retry.load(Relaxed));
        drop(guard);
        trim_copies(&pool, &retry, || false);
        assert!(weak.upgrade().is_some());
        trim_copies(&pool, &retry, || true);
        assert!(weak.upgrade().is_none());
        assert!(!retry.load(Relaxed));
        assert_eq!(next_signal(6), Some(7));
        assert_eq!(next_signal(u64::MAX - 1), None);
        assert_eq!(next_signal(u64::MAX), None);
    }

    #[test]
    fn transitions_and_shared_only_capture_preserve_live_readers() {
        use super::{Generator, keep_inputs, selected};
        for generator in Generator::BOTH {
            assert_eq!(selected((generator, 0)), None);
            assert_eq!(selected((generator, 1)), Some(generator));
            for requested in [0, 1] {
                assert!(keep_inputs(true, 0, true, requested));
                assert!(!keep_inputs(true, 0, false, requested));
                assert!(keep_inputs(false, 1, false, requested));
                assert_eq!(keep_inputs(false, 0, false, requested), requested > 0);
            }
        }
    }

    #[test]
    fn stale_success_or_miss_cannot_overwrite_a_new_pose() {
        use super::{AtomicU64, Publication, Release, current_inputs, publish_current};
        use std::sync::Mutex;
        let epoch = AtomicU64::new(7);
        let pending = Mutex::new((None, None));
        let pool = Mutex::new(Vec::<u8>::new());
        let publish = |captured, key, pose| publish_current(&pending, &epoch, captured, || true, |state| {
            if key != 0 { state.0 = pose; }
            state.1 = pose;
            pose.is_none()
        });
        assert_eq!(publish(7, 1, Some(1)), Publication::Accepted { cut: false });
        {
            let mut queue = pending.lock().unwrap();
            epoch.fetch_add(1, Release);
            *queue = (None, None);
        }
        assert_eq!(publish(8, 2, Some(2)), Publication::Accepted { cut: false });
        assert!(current_inputs(&pool, &epoch, 7).is_none());
        for (key, pose) in [(1, Some(1)), (1, None), (0, None)] {
            assert_eq!(publish(7, key, pose), Publication::Stale);
            assert_eq!(*pending.lock().unwrap(), (Some(2), Some(2)));
        }
        assert_eq!(publish(8, 0, None), Publication::Accepted { cut: true });
        assert_eq!(*pending.lock().unwrap(), (Some(2), None));
    }

    #[test]
    fn pacer_startup_is_cached_including_failure() {
        for result in [Ok(()), Err("no gameplay host"), Err("OS spawn error")] {
            let slot = std::sync::OnceLock::new();
            assert_eq!(super::start_worker(&slot, || result.map_err(str::to_owned)), result);
            assert_eq!(super::start_worker(&slot, || panic!()), result);
        }
    }

    #[test]
    fn cadence_due_tracks_phase_without_accumulating_wake_jitter() {
        use super::{Duration, Instant, cadence_due};
        let t = Instant::now();
        let ms = Duration::from_millis;
        let step = ms(8);
        assert_eq!(cadence_due(None, t, step), t + step);
        let previous = Some(t + step);
        // A millisecond of jitter in either direction leaves the deadline alone.
        for entry in [15, 16, 17] {
            assert_eq!(cadence_due(previous, t + ms(entry), step), t + ms(24));
        }
        // A late generated flip leaves at least 3/4 step for the kept one.
        assert_eq!(cadence_due(previous, t + ms(20), step), t + ms(26));
        // At half a step behind keep the full step, then catch up by 1/8.
        assert_eq!(cadence_due(previous, t + ms(12), step), t + ms(24));
        assert_eq!(cadence_due(previous, t + Duration::from_micros(11_500), step), t + ms(23));
        assert_eq!(cadence_due(previous, t + ms(8), step), t + ms(20));
    }

    #[test]
    fn pacer_timer_waits_and_consumes_one_wake_even_before_arming() {
        use super::{Duration, Instant, PacerTimer};
        let Some(timer) = PacerTimer::new() else { return };
        timer.wake();
        let distant = Instant::now() + Duration::from_secs(5);
        assert!(timer.wait_until(distant));
        assert!(Instant::now() < distant);
        let due = Instant::now() + Duration::from_millis(5);
        assert!(timer.wait_until(due));
        assert!(Instant::now() >= due);
    }

    #[test]
    fn pacer_timer_shutdown_interrupts_outstanding_wait() {
        use super::{Duration, Instant, PacerTimer};
        let Some(timer) = PacerTimer::new() else { return };
        std::thread::scope(|scope| {
            let (ready, start) = std::sync::mpsc::channel();
            let timer = &timer;
            let worker = scope.spawn(move || {
                let due = Instant::now() + Duration::from_secs(5);
                ready.send(()).unwrap();
                assert!(timer.wait_until(due));
                assert!(Instant::now() < due);
            });
            start.recv().unwrap();
            timer.wake();
            worker.join().unwrap();
        });
    }

    #[test]
    fn pacer_spin_is_bounded_and_can_be_disabled() {
        use super::parse_fg_spin_us;
        assert_eq!(parse_fg_spin_us(None), 750);
        assert_eq!(parse_fg_spin_us(Some("bad")), 750);
        assert_eq!(parse_fg_spin_us(Some("0")), 0);
        assert_eq!(parse_fg_spin_us(Some(" 1200 ")), 1200);
        assert_eq!(parse_fg_spin_us(Some("9999")), 3000);
    }

    #[test]
    fn pair_deadline_is_relative_to_actual_entry_even_when_present_blocks() {
        use super::{Cadence, Duration, Instant, Show};
        let us = Duration::from_micros;
        let t = Instant::now();
        for period in [33334, 25000, 16668] {
            for prep in [0, 6000, 9000] {
                let mut cadence = Cadence::default();
                assert_eq!(cadence.arrive(t, true), None);
                assert!(!cadence.permit(t, false));
                let entry = t + us(period + prep);
                assert_eq!(cadence.arrive(t + us(period), true), Some(us(period)));
                assert!(cadence.permit(entry, false));
                for block in [0, period / 2, period / 2 + 2000] {
                    let show = Show::Called { entered: entry, returned: entry + us(block), hr: 0 };
                    let due = show.due(us(period), None).unwrap();
                    assert_eq!(due - entry, us(period / 2));
                    if period == 16668 && prep == 9000 { assert_eq!(due - (t + us(period)), us(17334)); }
                    assert_eq!(due.saturating_duration_since(entry + us(block)), us((period / 2).saturating_sub(block)));
                    cadence.kept = Some(due);
                    cadence.paired = true;
                    assert!(!cadence.permit(due, false));
                    assert!(!cadence.permit(due + us(period / 2), true));
                    assert!(cadence.permit(entry + us(period), false));
                    assert!(!cadence.permit(due + us(period), false));
                }
            }
        }
    }

    #[test]
    fn pause_focus_and_recovery_reseed_the_estimate() {
        use super::{Cadence, Duration, Instant};
        let mut c = Cadence::default();
        let t = Instant::now();
        let ms = Duration::from_millis;
        assert_eq!(c.arrive(t, true), None);
        assert_eq!(c.arrive(t + ms(20), true), Some(ms(20)));
        assert_eq!(c.arrive(t + ms(50), true), Some(ms(30)));
        assert_eq!(c.interval, Some(ms(25)));
        assert_eq!(c.arrive(t + ms(151), true), None);
        assert_eq!(c.interval, None);
        assert_eq!(c.arrive(t + ms(152), true), Some(ms(1)));
        assert_eq!(c.interval, Some(ms(4)));
        assert_eq!(c.arrive(t + ms(153), false), None);
        assert_eq!(c.arrive(t + ms(200), true), None);
        assert_eq!(c.arrive(t + ms(216), true), Some(ms(16)));
        assert_eq!(c.interval, Some(ms(16)));
    }

    #[test]
    fn kept_retries_only_before_a_call_and_never_creates_a_failed_pair() {
        use super::{Duration, Instant, Show, deliver_kept};
        let t = Instant::now();
        for hr in [-1, 0, 1] {
            let mut calls = 0;
            let show = deliver_kept(true, || {
                calls += 1;
                Show::Called { entered: t, returned: t, hr }
            });
            assert_eq!(calls, 1);
            assert_eq!(show.due(Duration::from_millis(20), None).is_some(), hr == 0);
        }
        for paired in [true, false] {
            let mut calls = 0;
            let show = deliver_kept(paired, || { calls += 1; Show::NotSubmitted });
            assert_eq!(calls, if paired { 2 } else { 1 });
            assert!(show.due(Duration::from_millis(20), None).is_none());
        }
    }

    #[test]
    fn guide_copy_brackets_queue_specific_srvs_on_the_recording_list() {
        use crate::barriers::{ACCESS_SHADER_RESOURCE, holds, resolve_subresource_layout};
        let shape = [2, 2, 2];
        let entries = [([1, 0, 0, 0, 0, 0], 21), ([7, 0, 0, 0, 0, 0], 27)];
        let mut changes = Vec::new();
        super::guide_transitions(
            shape,
            |i| resolve_subresource_layout(shape, if i < 4 { 19 } else { 25 }, entries, i),
            |sub, layout| changes.push((sub[0], layout)),
        ).unwrap();
        assert_eq!(changes, [(1, 21), (7, 27)]);
        assert!(changes.iter().all(|&(_, layout)| holds(layout, ACCESS_SHADER_RESOURCE)));
    }

    #[test]
    fn history_gap_enforces_both_strict_limits_and_recovers() {
        use super::{Duration, history_gap};
        let ms = Duration::from_millis;
        let mut usual = None;
        assert!(!history_gap(&mut usual, ms(0)));
        assert_eq!(usual, None);
        assert!(!history_gap(&mut usual, ms(16)));
        assert!(!history_gap(&mut usual, ms(48)));
        assert_eq!(usual, Some(ms(20)));
        assert!(history_gap(&mut usual, ms(60) + Duration::from_micros(1)));
        assert_eq!(usual, None);
        assert!(!history_gap(&mut usual, ms(40)));
        assert!(!history_gap(&mut usual, ms(100)));
        assert!(history_gap(&mut usual, ms(100) + Duration::from_micros(1)));
        assert!(history_gap(&mut usual, ms(200)));
        assert!(!history_gap(&mut usual, ms(16)));
        assert_eq!(usual, Some(ms(16)));
    }

    #[test]
    fn frame_history_ignores_the_old_camera_on_reset_then_resumes_motion() {
        use super::View;
        let translation = |x| [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.0, 0.0, 1.0]];
        let camera = |x: f64| View {
            to_world: translation(x),
            from_world: translation(-x),
            to_clip: translation(0.0),
            from_clip: translation(0.0),
            near: 0.1,
            far: 100.0,
            fov: 1.0,
            aspect: 1.0,
        };
        let mut constants = crate::streamline::Constants::default();
        let mut earlier = None;
        for (x, requested, expected_reset, motion) in [
            (2.0, false, true, 0.0),
            (5.0, false, false, 3.0),
            (90.0, true, true, 0.0),
            (91.0, false, false, 1.0),
        ] {
            let current = camera(x);
            assert_eq!(current.set_history(&mut constants, earlier.as_ref(), requested), expected_reset);
            assert_eq!(constants.reset, u8::from(expected_reset));
            assert_eq!(constants.clip_to_prev_clip, super::single(&translation(motion)));
            assert_eq!(constants.prev_clip_to_clip, super::single(&translation(-motion)));
            earlier = Some(current);
        }
    }

    #[test]
    fn nr_preserves_warp_only_inputs_and_explicit_misses() {
        for value in [Some(7), None] {
            let mut slot = Some(value);
            assert_eq!(super::read_nr(&mut slot, true, |i| Some(*i)), value);
            assert_eq!(slot, Some(value));
            assert_eq!(super::read_nr(&mut slot, false, |i| Some(*i)), value);
            assert_eq!(slot, None);
            assert_eq!(super::read_nr(&mut slot, false, |i| Some(*i)), None);
        }
    }

    #[test]
    fn distortion_field_and_warped_picture_are_paired() {
        use crate::framewarp::WarpPath::{FrameGeneration, RotationField};
        for recorded in [false, true] {
            assert!(!super::use_warped_picture(None, true, recorded));
            assert!(!super::use_warped_picture(Some(RotationField), false, recorded));
            assert!(!super::use_warped_picture(Some(FrameGeneration), false, recorded));
            assert!(super::use_warped_picture(Some(FrameGeneration), true, recorded));
            assert_eq!(super::use_warped_picture(Some(RotationField), true, recorded), recorded);
        }
    }

    #[test]
    fn dlss_support_status_fits_f10_and_preserves_other_failures() {
        // settings/menu.rs reserves one column at each edge of its 76-column panel.
        for code in [2, 3, 4, 6, 7, 42, i32::MIN, i32::MAX] {
            let why = format!("DLSS: {}", crate::streamline::support_error(code));
            let text = super::unavailable_status(&why);
            assert!(text.starts_with(&format!("DLSS error {code} - ")));
            assert!(text.chars().count() <= 74, "{text}");
            assert!(super::unavailable_status(&format!("{why}; FSR: missing")).ends_with("; FSR: missing."));
        }
        for why in ["FSR: missing", "DLSS: no camera", "DLSS: no camera; FSR: missing"] {
            assert_eq!(super::unavailable_status(why), format!("Not there: {why}."));
        }
    }

    #[test]
    fn abandoned_recording_cannot_clear_or_replay_inputs_after_pointer_reuse() {
        use super::{This, discard_pending, record_pending, submit_pending};
        let ids = [0u32; 2];
        let [a, b]: [This; 2] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
        for stale in [None, Some("discarded")] {
            let mut pending = Vec::new();
            record_pending(&mut pending, a as usize, stale);
            record_pending(&mut pending, b as usize, Some("valid"));
            discard_pending(&mut pending, a as usize);
            let mut seen = Vec::new();
            submit_pending(&mut pending, &[b, a], |input| seen.push(input));
            assert_eq!(seen, [Some("valid")]);
        }
    }

    #[test]
    fn frame_history_recovers_after_a_missed_copy_with_one_reset() {
        use super::{This, carry_reset, discard_pending, record_pending, submit_pending};

        let ids = [0u32; 2];
        let [a, b]: [This; 2] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
        // The bool represents the input's reset flag, without GPU resources.
        let mut pending = Vec::new();
        let record = |p: &mut Vec<(usize, Option<bool>)>, list: This, mut next: Option<bool>| {
            let key = list as usize;
            let prior = p.iter_mut().find(|(k, _)| *k == key).map(|(_, input)| input);
            carry_reset(prior, &mut next, |flag| flag);
            record_pending(p, key, next);
        };
        let present = |p: &mut Vec<(usize, Option<bool>)>, lists: &[This]| {
            let mut submitted: Option<Option<bool>> = None;
            for list in lists {
                submit_pending(p, std::slice::from_ref(list), |mut input| {
                    carry_reset(submitted.as_mut(), &mut input, |flag| flag);
                    submitted = Some(input);
                });
            }
            submitted.flatten()
        };
        for previous in [None, Some(true), Some(false)] {
            for same in [true, false] {
                record(&mut pending, a, previous);
                record(&mut pending, if same { a } else { b }, Some(false));
                assert_eq!(present(&mut pending, &[a, b]), Some(previous.unwrap_or(true)));
                record(&mut pending, b, Some(false));
                assert_eq!(present(&mut pending, &[b]), Some(false));
            }
        }
        record(&mut pending, a, None);
        discard_pending(&mut pending, a as usize);
        record(&mut pending, a, Some(false));
        assert_eq!(present(&mut pending, &[a]), Some(false));
        record(&mut pending, a, Some(true));
        record(&mut pending, b, None);
        assert_eq!(present(&mut pending, &[a, b]), None);
        let others = [0u32; COPY_SLOTS];
        record(&mut pending, a, None);
        for id in &others {
            record(&mut pending, std::ptr::from_ref(id).cast(), Some(false));
        }
        record(&mut pending, b, Some(false));
        assert_eq!(present(&mut pending, &[a, b]), Some(true));
        assert_eq!(pending.len(), COPY_SLOTS);
        record(&mut pending, a, None);
        record(&mut pending, b, Some(false));
        assert_eq!(present(&mut pending, &[b, a]), None);
    }

    #[test]
    fn missed_upscale_invalidates_only_the_matching_submission() {
        use super::{This, record_pending, submit_pending};

        // Only addresses are compared. No command list or GPU resources are needed.
        let ids = [0u32; 3];
        let [a, b, unrelated]: [This; 3] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
        let mut pending = Vec::new();
        let mut submitted = Some("previous");
        record_pending(&mut pending, a as usize, Some("stale"));
        record_pending(&mut pending, b as usize, Some("other"));
        record_pending(&mut pending, a as usize, None);
        submit_pending(&mut pending, &[unrelated], |input| submitted = input);
        assert_eq!(submitted, Some("previous"));
        submit_pending(&mut pending, &[b], |input| submitted = input);
        assert_eq!(submitted, Some("other"));
        submit_pending(&mut pending, &[a], |input| submitted = input);
        assert_eq!(submitted, None);
        assert!(pending.is_empty());

        // A later success on the same list supersedes a miss. Submission order wins.
        record_pending(&mut pending, a as usize, None);
        record_pending(&mut pending, a as usize, Some("recovered"));
        record_pending(&mut pending, b as usize, None);
        let mut events = Vec::new();
        submit_pending(&mut pending, &[b, a, b], |input| events.push(input));
        assert_eq!(events, [None, Some("recovered")]);
        assert!(pending.is_empty());
    }

    #[test]
    fn dlss_status_separates_configured_and_reported_frames() {
        assert_eq!(dlss_status(3, 1, None), "DLSS: taken at the title's next present. 4x requested, cap 2x.");
        let mut seen = 0;
        assert!(dlss_status(1, 3, Some(seen)).contains("waiting for samples"));
        // A reported 1 stays 1 even during F9's five-present grace period.
        for _ in 0..5 {
            seen = recent_presents(seen, true, Some((0, 1, 1)));
        }
        assert_eq!(dlss_status(1, 3, Some(seen)), "DLSS 2x configured, recent average 1.0x.");
        assert_eq!(
            dlss_status(3, 1, Some(seen)),
            "DLSS 2x configured, recent average 1.0x. 4x requested, cap 2x."
        );
        for _ in 0..4 {
            seen = recent_presents(seen, true, Some((0, 2, 1)));
        }
        assert!(dlss_status(1, 3, Some(seen)).ends_with("1.5x."));
        for _ in 0..4 {
            seen = recent_presents(seen, true, Some((0, 2, 1)));
        }
        assert!(dlss_status(1, 3, Some(seen)).ends_with("2.0x."));
    }

    #[test]
    fn reset_present_is_discarded_when_its_count_arrives() {
        let skip = AtomicBool::new(false);
        let mut history = 0;
        for (reset, count, expected) in [(false, 3, 3), (true, 3, 0), (false, 1, 0), (false, 3, 3)] {
            history = recent_presents(history, continuous_interval(&skip, reset), Some((0, count, 3)));
            assert_eq!(history, expected);
        }
    }

    #[test]
    fn dlss_status_discards_stale_and_unavailable_counts() {
        let prior = recent_presents(0, true, Some((0, 4, 3)));
        assert!(dlss_status(3, 3, Some(prior)).ends_with("4.0x."));
        assert_eq!(recent_presents(prior, false, Some((0, 4, 3))), 0);
        for invalid in [None, Some((1, 2, 1)), Some((0, 0, 1)), Some((0, u32::MAX, 1))] {
            assert_eq!(recent_presents(prior, true, invalid), 0);
        }
    }

    #[test]
    fn dlssg_failed_query_or_bad_status_releases_reserve() {
        for active in 1..=3 {
            assert_eq!(super::streamline_reserve(active, Some((0, 1, 3))), active);
            assert_eq!(super::streamline_reserve(active, None), 0);
            assert_eq!(super::streamline_reserve(active, Some((2, 4, 3))), 0);
        }
    }

    // Serialize the two tests that write the shared observation and reserve.
    static STREAMLINE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn streamline_reserve_survives_a_pause() {
        let _guard = STREAMLINE_TEST.lock().unwrap();
        super::note_streamline(1, true, Some((0, 2, 1)));
        for _ in 0..2 {
            super::pause_streamline();
            assert_eq!(super::reserved_generated_each(), 1);
            assert_eq!(super::live().running, None);
        }
        super::forget_streamline();
        assert_eq!(super::reserved_generated_each(), 0);
    }

    #[test]
    fn f10_sees_generation_only_while_streamline_shows_generated_frames() {
        use super::{Backend, OBSERVED, before_resize, forget_streamline, note_streamline, pause_streamline};
        let _guard = STREAMLINE_TEST.lock().unwrap();
        let running = || super::live().running;
        let generate = || note_streamline(3, true, Some((0, 4, 3)));
        assert_eq!(running(), None, "no present observed yet");
        generate();
        assert_eq!(super::reserved_generated_each(), 3);
        assert_eq!(running(), Some((Backend::Dlss, 4)));
        // A late count never passes the rate asked for.
        note_streamline(1, true, Some((0, 4, 3)));
        assert_eq!(running(), Some((Backend::Dlss, 2)));

        // A failed or single present, an error, no reading, and a reading
        // across a pause or a camera cut.
        for (continuous, state, reserved) in [
            (true, Some((0, 1, 3)), 3),
            (true, Some((0, 0, 3)), 3),
            (true, Some((2, 4, 3)), 0),
            (true, None, 0),
            (false, Some((0, 4, 3)), 3),
        ] {
            generate();
            note_streamline(3, continuous, state);
            assert_eq!(running(), None, "{continuous} {state:?}");
            assert_eq!(super::reserved_generated_each(), reserved, "{continuous} {state:?}");
        }
        generate();
        pause_streamline();
        assert_eq!(super::reserved_generated_each(), 3);
        assert_eq!(running(), None, "paused for a frame without inputs");
        for backend in Backend::ALL {
            OBSERVED.shown(backend, 2);
            before_resize();
            assert_eq!(running(), None, "{backend:?} across a resize");
        }
        forget_streamline();
    }

    #[test]
    fn input_copy_pool_uses_only_idle_slots() {
        let pool: Vec<_> = (0..COPY_SLOTS).map(Arc::new).collect();
        let mut in_flight = pool.clone();
        assert_eq!(copy_slot(&pool[..COPY_SLOTS - 1], |_| true), Some(CopySlot::New));
        assert_eq!(copy_slot(&pool, |_| true), None);

        let last = COPY_SLOTS - 1;
        in_flight.pop();
        assert_eq!(copy_slot(&pool, |&key| key == last), Some(CopySlot::Reuse(last)));
        assert_eq!(copy_slot(&pool, |&key| key == 0), Some(CopySlot::Replace(last)));
    }

    #[test]
    fn input_copy_pool_lets_unused_pairs_go() {
        // (render size, frame last used)
        type Pair = (u32, AtomicU64);
        let pair = |size, used| Arc::new((size, AtomicU64::new(used)));
        let old = |now: u64| move |p: &Pair| now - p.1.load(Relaxed) >= 300;
        // A burst filled the pool at one size, then the size changed.
        let mut pool: Vec<Arc<Pair>> = (0..9).map(|_| pair(1440, 0)).collect();
        pool.extend((0..3).map(|_| pair(1080, 0)));
        let held = pool[0].clone();
        for frame in 1..=300 {
            // Two frames in flight, each with a pair of its own.
            let in_flight: Vec<_> = (0..2).map(|_| {
                let Some(CopySlot::Reuse(at)) = copy_slot(&pool, |p| p.0 == 1080) else { panic!("no idle pair") };
                pool[at].1.store(frame, Relaxed);
                pool[at].clone()
            }).collect();
            let gone = take_old(&mut pool, old(frame));
            assert_eq!(gone.len(), if frame == 300 { 9 } else { 0 });
            drop(in_flight);
        }
        // The held pair stays whatever its age, and goes once it is free.
        assert_eq!(pool.iter().map(|p| p.0).collect::<Vec<_>>(), [1440, 1080, 1080]);
        drop(held);
        assert_eq!(take_old(&mut pool, old(301)).len(), 1);
    }

    #[test]
    fn the_titles_reset_stands_only_where_a_cut_is_not_ruled_out() {
        use super::{Pose, kept_reset};
        let at = |x: f64| -> Pose { ([x, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0) };
        // The frame after, the camera a step on: dropped.
        assert!(!kept_reset(true, Some((10, Some(at(0.0)))), 11, Some(at(0.5))));
        // None where the title asked none, even across a cut.
        assert!(!kept_reset(false, Some((10, Some(at(0.0)))), 11, Some(at(50.0))));
        // A cut, a frame without a dispatch, a camera not known, no dispatch before.
        assert!(kept_reset(true, Some((10, Some(at(0.0)))), 11, Some(at(50.0))));
        assert!(kept_reset(true, Some((10, Some(at(0.0)))), 12, Some(at(0.5))));
        assert!(kept_reset(true, Some((10, None)), 11, Some(at(0.5))));
        assert!(kept_reset(true, Some((10, Some(at(0.0)))), 11, None));
        assert!(kept_reset(true, None, 11, Some(at(0.5))));
        // A turn past 45 degrees, or the field of view a quarter wider.
        let turned: Pose = ([0.0; 3], [0.0, 0.0, -1.0], 1.0);
        assert!(kept_reset(true, Some((10, Some(at(0.0)))), 11, Some(turned)));
        let zoomed: Pose = ([0.0; 3], [0.0, 0.0, 1.0], 1.3);
        assert!(kept_reset(true, Some((10, Some(at(0.0)))), 11, Some(zoomed)));
    }

    #[test]
    fn fg_input_sanitizers_guard_non_finite_jitter_and_motion_scale() {
        use super::{sanitize_fg_jitter, sanitize_fg_scale};
        assert_eq!(sanitize_fg_jitter([0.25, -0.5]), [0.25, -0.5]);
        assert_eq!(sanitize_fg_jitter([f32::NAN, f32::INFINITY]), [0.0, 0.0]);
        assert_eq!(sanitize_fg_scale([-1280.0, 720.0]), [-1280.0, 720.0]);
        assert_eq!(sanitize_fg_scale([0.0, f32::NAN]), [1.0, 1.0]);
        assert_eq!(sanitize_fg_scale([f32::NEG_INFINITY, 1.0]), [1.0, 1.0]);
    }

    #[test]
    fn reflex_present_frame_marks_title_presents_and_skips_pacer() {
        // Title-thread Generated(0) and real_only Kept both pass mark_reflex=true;
        // background pacer and catch-up pass mark_reflex=false.
        assert_eq!(super::reflex_present_frame(true, 42), 42);
        assert_eq!(super::reflex_present_frame(false, 42), 0);
        assert_eq!(super::reflex_present_frame(true, 0), 0);
    }

    #[test]
    fn shown_extra_requires_an_accepted_base_present() {
        assert_eq!(super::shown_extra(true, 0, 2, true, 0, 1), 1);
        assert_eq!(super::shown_extra(true, 0, 1, true, 3, 2), 2);
        assert_eq!(super::shown_extra(true, 0, 1, false, 3, 2), 0);
        // Occluded or failed base Present must never fabricate generated frames on F9.
        assert_eq!(super::shown_extra(false, 0, 2, true, 0, 1), 0);
        assert_eq!(super::shown_extra(false, 0, 1, true, 3, 2), 0);
    }

    #[test]
    fn mvfg_relaxed_cadence_survives_driving_jitter_and_hitches() {
        use super::{Cadence, Duration, Instant};
        let mut c = Cadence::default();
        let t = Instant::now();
        let ms = Duration::from_millis;
        assert_eq!(c.arrive_with(t, true, true), None);
        assert!(!c.permit_with(t, false, true));
        // 18 FPS base (56 ms), followed by 250 ms streaming hitch: clamped to 100 ms, never wiped.
        assert_eq!(c.arrive_with(t + ms(56), true, true), Some(ms(56)));
        assert_eq!(c.interval, Some(ms(56)));
        assert_eq!(c.arrive_with(t + ms(306), true, true), Some(ms(250)));
        assert_eq!(c.interval, Some(ms(78)));
        // Routine driving variance and catch-up still permit MVFG (no 2-3 frame cut cascade).
        c.kept = Some(t + ms(334));
        c.paired = true;
        assert!(c.permit_with(t + ms(410), false, true));
        assert!(c.permit_with(t + ms(360), true, true));
        // Genuine >500 ms pause or alt-tab still reseeds cleanly.
        assert_eq!(c.arrive_with(t + ms(900), true, true), None);
        assert_eq!(c.interval, None);
    }

    #[test]
    fn due_from_return_prevents_zero_ms_bunching_after_blocking_present() {
        use super::{Duration, Instant, Show};
        let t = Instant::now();
        let ms = Duration::from_millis;
        // 18 FPS (56 ms interval, 28 ms half-step); Present blocked for 29 ms.
        let show = Show::Called { entered: t, returned: t + ms(29), hr: 0 };
        let old_due = show.due(ms(56), None).unwrap();
        assert!(old_due <= t + ms(29), "old entry-anchored due fires immediately");
        let new_due = show.due_from_return(ms(56), None).unwrap();
        assert_eq!(new_due, t + ms(29) + ms(28));
        // Even with a lagging previous kept deadline, floor stays >= 3/4 step after return.
        let lagged = show.due_from_return(ms(56), Some(t)).unwrap();
        assert!(lagged >= t + ms(29) + ms(21));
    }

    #[test]
    fn turn_threshold_rate_scales_with_frame_time_and_caps_cuts() {
        use super::{Duration, TURN_RESET_RATE_CAP_DEG, turn_threshold_degrees};
        let ms = Duration::from_millis;
        // Legacy per-frame mode unchanged when rate is 0.
        assert_eq!(turn_threshold_degrees(8.0, 0.0, ms(56)), 8.0);
        // Rate mode (260 deg/s): 8.67 deg at 30 FPS, 14.56 deg at 18 FPS, capped at 25 deg on hitches.
        let at_30 = turn_threshold_degrees(8.0, 260.0, ms(33));
        let at_18 = turn_threshold_degrees(8.0, 260.0, ms(56));
        assert!((at_30 - 8.58).abs() < 0.05, "{at_30}");
        assert!((at_18 - 14.56).abs() < 0.05, "{at_18}");
        assert_eq!(turn_threshold_degrees(8.0, 260.0, ms(200)), TURN_RESET_RATE_CAP_DEG);
        // Floor prevents tiny thresholds at 120+ FPS.
        assert_eq!(turn_threshold_degrees(8.0, 260.0, ms(8)), 8.0);
    }

    #[test]
    fn mvfg_excess_kept_fence_bounds_queue_and_allows_pacer_delivery() {
        use std::collections::VecDeque;
        use super::{DEFAULT_MVFG_MAX_INFLIGHT, excess_kept_fence, parse_mvfg_max_inflight};

        assert_eq!(parse_mvfg_max_inflight(None), DEFAULT_MVFG_MAX_INFLIGHT);
        assert_eq!(DEFAULT_MVFG_MAX_INFLIGHT, 0);
        assert_eq!(parse_mvfg_max_inflight(Some("0")), 0);
        assert_eq!(parse_mvfg_max_inflight(Some("off")), 0);
        assert_eq!(parse_mvfg_max_inflight(Some("1")), 1);
        assert_eq!(parse_mvfg_max_inflight(Some("2")), 2);
        assert_eq!(parse_mvfg_max_inflight(Some("99")), 4);

        let mut q = VecDeque::new();
        // Empty queue or single pending kept never deadlocks or blocks.
        assert_eq!(excess_kept_fence(&mut q, false, 0, 1), None);
        assert_eq!(excess_kept_fence(&mut q, true, 0, 1), None);

        // One submitted kept + one pending kept in pacer waiting -> wait on already-signaled K1.
        q.push_back(10);
        assert_eq!(excess_kept_fence(&mut q, false, 0, 1), None);
        assert_eq!(excess_kept_fence(&mut q, true, 0, 1), Some(10));

        // Once K1 completes on GPU, pruned cleanly and no wait needed.
        assert_eq!(excess_kept_fence(&mut q, true, 10, 1), None);
        assert!(q.is_empty());

        // Backlog of 3 submitted kept frames with limit=1 -> wait directly on K2 to drain K1 & K2.
        q.extend([20, 30, 40]);
        assert_eq!(excess_kept_fence(&mut q, false, 10, 1), Some(30));
        // Limit 0 or device-removed (u64::MAX) disables waiting.
        assert_eq!(excess_kept_fence(&mut q, true, 10, 0), None);
        assert_eq!(excess_kept_fence(&mut q, true, u64::MAX, 1), None);
    }
}

fn shown_extra(accepted: bool, status: u32, presented: u32, focused: bool, grace: u32, active_count: u32) -> u32 {
    if !accepted {
        0
    } else if presented >= 2 {
        presented - 1
    } else if status == 0 && focused && grace > 0 {
        active_count
    } else {
        0
    }
}

fn reflex_present_frame(mark_reflex: bool, presenting: u64) -> u64 {
    if mark_reflex { presenting } else { 0 }
}

fn record_slot_present(fences: &mut [u64], slot: usize, fence: u64) {
    if let Some(entry) = fences.get_mut(slot) {
        *entry = fence;
    }
}

fn slot_present_wait(fences: &[u64], slot: usize) -> Option<u64> {
    fences.get(slot).copied().filter(|&v| v != 0)
}

#[cfg(test)]
mod pacing_tests {
    use super::*;
    #[test]
    fn native_pauses_without_forgetting_configuration() {
        for generator in [Generator::Mvfg, Generator::Fsr] {
            for each in [0, 1, 3] {
                assert_eq!(with_inputs((generator, each), false), (generator, 0));
                assert_eq!(with_inputs((generator, each), true), (generator, each));
            }
        }
        assert_eq!([0, 3999, 4000, 12000, 24000, 36000, 50000].map(gap_bin), [0, 0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn gpu_period_tracks_completion_and_paced_slice_drains_backlog() {
        let ms = Duration::from_millis;
        let t = Instant::now();
        let mut last = None;
        let mut period = None;
        // First frame seeds from clamped CPU fallback.
        assert_eq!(update_gpu_period(&mut last, &mut period, t, ms(56)), ms(56));
        // Steady 56 ms GPU completions stay at 56 ms.
        assert_eq!(update_gpu_period(&mut last, &mut period, t + ms(56), ms(50)), ms(56));
        // Step shift to 40 ms smooths 3:1 toward 40 ms (52 ms).
        assert_eq!(update_gpu_period(&mut last, &mut period, t + ms(96), ms(50)), ms(52));
        // >500 ms pause resets EMA cleanly.
        assert_eq!(update_gpu_period(&mut last, &mut period, t + ms(700), ms(48)), ms(48));
        assert_eq!(period, None);

        // Slice spacing: half period at 2x when caught up; gentle compression on backlog without 0 ms stomp.
        assert_eq!(paced_slice(ms(56), 1, 0), ms(28));
        assert_eq!(paced_slice(ms(56), 1, 1), ms(21));
        assert_eq!(paced_slice(ms(56), 1, 2), ms(14));
        // High-FPS floor never exceeds base slice.
        assert_eq!(paced_slice(ms(16), 1, 1), ms(8));
        assert_eq!(paced_slice(ms(16), 1, 2), ms(6));
        // 3x and 4x divide evenly.
        assert_eq!(paced_slice(ms(60), 2, 0), ms(20));
        assert_eq!(paced_slice(ms(60), 3, 0), ms(15));
    }

    #[test]
    fn slot_present_fence_tracks_each_ring_slot_and_skips_zero() {
        let mut fences = [0u64; MVFG_RING];
        assert_eq!(slot_present_wait(&fences, 0), None);
        assert_eq!(slot_present_wait(&fences, MVFG_RING), None);

        record_slot_present(&mut fences, 1, 42);
        record_slot_present(&mut fences, MVFG_RING, 99);
        assert_eq!(slot_present_wait(&fences, 0), None);
        assert_eq!(slot_present_wait(&fences, 1), Some(42));
        assert_eq!(slot_present_wait(&fences, 2), None);

        record_slot_present(&mut fences, 1, 57);
        assert_eq!(slot_present_wait(&fences, 1), Some(57));
    }
}
