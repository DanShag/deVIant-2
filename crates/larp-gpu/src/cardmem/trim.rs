//! Background VRAM trimmer (`LARP_VRAM_TRIM`, default on): a `larp-vram-trim`
//! thread at below-normal priority inspects card VRAM figures every 250 ms.
//! Once a second (and immediately on entering [`Tier::Over`]) it sweeps idle
//! copy slabs (`crate::ownedslab::sweep`). At 88% of budget (`Tier::Critical`)
//! and above, it releases ONLY empty idle heaps and spare layer caches — never
//! touching active title memory or our MVFG headroom reserve — with a 1 to 30 s
//! exponential backoff when a pass finds nothing to reclaim.
//!
//! Ported/adapted from recompdev/tequila 2dc2158 (`crates/larp-gpu/src/cardmem/trim.rs`,
//! GPL-3.0-or-later), originally adapted from larp-more-better v0.7.0 (`862f596`)
//! and Kelvaroq's `card_budget/trim.rs` (GPL-3.0-or-later).

pub(crate) mod rules;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant};

use rules::{Load, Tier};

fn parse_trim_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_trim_enabled(std::env::var("LARP_VRAM_TRIM").ok().as_deref());
        tracing::info!(
            on,
            "card memory: background VRAM trim (LARP_VRAM_TRIM: >=88% releases idle empty heaps and spare caches on 1..30 s cooldown; past budget at once)"
        );
        on
    })
}

/// Testable seam without D3D12.
pub(crate) trait Sources {
    fn now_ms(&self) -> u64;
    fn release_empty_heaps(&mut self, tier: Tier) -> u64;
    fn sweep(&mut self);
}

pub(crate) const HEAP_COOLDOWN_LEAST_MS: u64 = 1_000;
pub(crate) const HEAP_COOLDOWN_MOST_MS: u64 = 30_000;
const SWEEP_TICKS: u64 = 1000 / rules::TICK_MS;

pub(crate) struct State {
    tier: Tier,
    ticks: u64,
    heaps_after_ms: u64,
    heaps_cooldown_ms: u64,
}

impl State {
    pub(crate) const fn new() -> Self {
        Self { tier: Tier::Calm, ticks: 0, heaps_after_ms: 0, heaps_cooldown_ms: 0 }
    }
}

#[derive(Debug, Default)]
pub(crate) struct Tick {
    pub(crate) tier: Option<Tier>,
    pub(crate) was: Option<Tier>,
    pub(crate) released: bool,
    pub(crate) released_bytes: u64,
}

pub(crate) fn step(state: &mut State, load: Option<Load>, sources: &mut impl Sources, tiered: bool) -> Tick {
    state.ticks = state.ticks.saturating_add(1);
    let was = state.tier;
    let tier = load.filter(|_| tiered).map_or(Tier::Calm, |l| rules::tier(&l, was));
    state.tier = tier;
    let entered_over = tier == Tier::Over && was < Tier::Over;
    if entered_over || state.ticks.is_multiple_of(SWEEP_TICKS) {
        sources.sweep();
    }
    let mut out = Tick { tier: Some(tier), was: Some(was), ..Tick::default() };
    if tier < Tier::Critical {
        return out;
    }
    let now = sources.now_ms();
    if now < state.heaps_after_ms && !entered_over {
        return out;
    }
    out.released = true;
    out.released_bytes = sources.release_empty_heaps(tier);
    state.heaps_cooldown_ms = if out.released_bytes > 0 {
        HEAP_COOLDOWN_LEAST_MS
    } else {
        state.heaps_cooldown_ms.saturating_mul(2).clamp(HEAP_COOLDOWN_LEAST_MS, HEAP_COOLDOWN_MOST_MS)
    };
    state.heaps_after_ms = now.saturating_add(state.heaps_cooldown_ms);
    out
}

static TIER: AtomicU8 = AtomicU8::new(Tier::Calm as u8);
static AT_ONCE: AtomicBool = AtomicBool::new(false);
static THREAD: OnceLock<std::thread::Thread> = OnceLock::new();
/// `[ticks, wakes, releases, bytes released]`.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.load(Ordering::Relaxed) || STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let made = std::thread::Builder::new().name("larp-vram-trim".to_owned()).spawn(|| {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        // SAFETY: lowering our own background worker thread's priority.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
        let tiered = on();
        let mut state = State::new();
        let mut said = Said::default();
        let mut next = Instant::now() + Duration::from_millis(rules::TICK_MS);
        loop {
            std::thread::park_timeout(next.saturating_duration_since(Instant::now()));
            let fresh = AT_ONCE.swap(false, Ordering::AcqRel);
            let periodic = periodic_due(&mut next, Instant::now());
            if fresh || periodic {
                live_tick(fresh, tiered, &mut state, &mut said);
            }
        }
    });
    match made {
        Ok(handle) => {
            let _ = THREAD.set(handle.thread().clone());
        }
        Err(e) => tracing::warn!(error = %e, "card memory: no thread for the VRAM trim"),
    }
}

pub(crate) fn wake() {
    AT_ONCE.store(true, Ordering::Release);
    if let Some(thread) = THREAD.get() {
        thread.unpark();
    }
}

fn since_start_ms() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_millis() as u64
}

struct Live;

impl Sources for Live {
    fn now_ms(&self) -> u64 {
        since_start_ms()
    }

    fn release_empty_heaps(&mut self, tier: Tier) -> u64 {
        let card = || crate::hostmem::now().total(crate::hostmem::Place::Card);
        let before = card();
        let spare_idle_ms = if tier >= Tier::Over { 1_000 } else { 5_000 };
        let queued_spares = crate::heaps::trim_idle_card_spares_for(spare_idle_ms);
        crate::mips::trim_read_pool();
        crate::detile_gpu::trim_idle();
        let kept_reclaimed = if tier >= Tier::Over {
            crate::mips::trim_kept_pressure(128 << 20, 0)
        } else {
            let figures = crate::cardmem::figures();
            let high_pressure = crate::cardmem::pressure_level() >= 2
                || figures.is_some_and(|f| f.budget != 0 && f.used >= f.target());
            if high_pressure {
                crate::mips::trim_kept_pressure(64 << 20, 64 << 20)
            } else {
                0
            }
        };
        if tier >= Tier::Over {
            crate::rt::trim_live_tables();
        }
        let sync_dropped = before.saturating_sub(card());
        sync_dropped.max(kept_reclaimed).saturating_add(queued_spares)
    }

    fn sweep(&mut self) {
        crate::ownedslab::sweep();
    }
}

/// Immediate reclaim pass invoked on real D3D12 OOM/commit refusal (`super::commit`).
pub(super) fn trim_urgent() -> u64 {
    let mut live = Live;
    live.sweep();
    let immediate_spares = crate::heaps::trim_idle_card_spares_for(0);
    immediate_spares.saturating_add(live.release_empty_heaps(Tier::Over))
}

#[derive(Default)]
struct Said {
    ticks: u64,
    releases: u64,
}

fn figures_readonly(fresh: bool) -> Option<super::Figures> {
    if !fresh && let Ok(look) = super::LOOK.try_lock() {
        return look.figures;
    }
    super::fresh_figures()
}

fn periodic_due(next: &mut Instant, now: Instant) -> bool {
    if now < *next {
        return false;
    }
    *next = now + Duration::from_millis(rules::TICK_MS);
    true
}

fn live_tick(at_once: bool, tiered: bool, state: &mut State, said: &mut Said) {
    let figures = figures_readonly(at_once);
    let load = figures.map(|f| Load { used: f.used, budget: f.budget });
    let mut live = Live;
    let tick = step(state, load, &mut live, tiered);
    let tier = tick.tier.unwrap_or(Tier::Calm);
    TIER.store(tier as u8, Ordering::Relaxed);
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(u64::from(at_once), Ordering::Relaxed);
    if tick.released {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
        COUNTS[3].fetch_add(tick.released_bytes, Ordering::Relaxed);
    }
    said.ticks += 1;
    let changed = tick.was != tick.tier;
    let releases = COUNTS[2].load(Ordering::Relaxed);
    if changed || (said.ticks >= 30_000 / rules::TICK_MS && releases != said.releases) {
        said.ticks = 0;
        said.releases = releases;
        let l = load.unwrap_or(Load { used: 0, budget: 0 });
        tracing::info!(
            "vram trim: tier {}{}; use {}% ({} / {} MB); {} releases ({} MB)",
            tier.name(),
            if changed { format!(" (was {})", tick.was.unwrap_or(Tier::Calm).name()) } else { String::new() },
            l.used_pct(),
            l.used >> 20,
            l.budget >> 20,
            releases,
            COUNTS[3].load(Ordering::Relaxed) >> 20,
        );
    }
}

pub(crate) fn summary_line() -> String {
    format!(
        "; vram trim (LARP_VRAM_TRIM {}): tier {}, {} ticks ({} wakes), {} releases ({} MB)",
        if on() { "on" } else { "off" },
        Tier::of(TIER.load(Ordering::Relaxed)).name(),
        COUNTS[0].load(Ordering::Relaxed),
        COUNTS[1].load(Ordering::Relaxed),
        COUNTS[2].load(Ordering::Relaxed),
        COUNTS[3].load(Ordering::Relaxed) >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        ms: u64,
        releases: u32,
        gives: u64,
        sweeps: u32,
    }

    impl Sources for Fake {
        fn now_ms(&self) -> u64 {
            self.ms
        }
        fn release_empty_heaps(&mut self, _: Tier) -> u64 {
            self.releases += 1;
            self.gives
        }
        fn sweep(&mut self) {
            self.sweeps += 1;
        }
    }

    const GIB: u64 = 1 << 30;

    fn fake() -> Fake {
        Fake { ms: 0, releases: 0, gives: 0, sweeps: 0 }
    }

    #[test]
    fn trim_switch_defaults_on() {
        assert!(parse_trim_enabled(None));
        assert!(parse_trim_enabled(Some("1")));
        assert!(!parse_trim_enabled(Some("0")));
        assert!(!parse_trim_enabled(Some(" OFF ")));
    }

    #[test]
    fn under_critical_nothing_is_released_but_slabs_are_swept() {
        let mut state = State::new();
        let mut fake = fake();
        let load = Load { used: 6 * GIB, budget: 8 * GIB };
        for _ in 0..100 {
            let tick = step(&mut state, Some(load), &mut fake, true);
            assert!(!tick.released);
        }
        assert_eq!(fake.releases, 0);
        assert_eq!(fake.sweeps, 100 / SWEEP_TICKS as u32);
    }

    #[test]
    fn fruitless_releases_back_off_under_pressure_and_entering_over_releases_immediately() {
        let mut state = State::new();
        let mut fake = fake();
        let load = Load { used: 7500 << 20, budget: 8000 << 20 };
        for _ in 0..40 {
            step(&mut state, Some(load), &mut fake, true);
            fake.ms += 250;
        }
        assert_eq!(fake.releases, 4);
        assert_eq!(state.heaps_cooldown_ms, 8_000);
        let over = Load { used: 8100 << 20, budget: 8000 << 20 };
        let tick = step(&mut state, Some(over), &mut fake, true);
        assert!(tick.released);
        assert_eq!(fake.releases, 5);
    }
}
