//! Optional CPU-side record of real title presents. The runner arms this
//! with a file in its private data directory after capture and settling.
//! Never poll the filesystem or dump samples inside a measured window.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// Count stages of successfully constructed host pipelines only, after all
// retries. Neither a replacement load nor a skipped disk blob proves use.
static FINAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn track_pipelines() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LARP_BENCH_WINDOWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .is_some_and(|n| (1..=128).contains(&n))
    })
}

fn mode(replaced: bool, fallback: bool) -> usize {
    if fallback { 2 } else { usize::from(replaced) }
}

pub(crate) fn final_stage(
    hash: &str,
    replaced: bool,
    fallback: bool,
    memory: bool,
    structures: bool,
) {
    FINAL[mode(replaced, fallback)].fetch_add(1, Relaxed);
    if matches!(
        hash,
        "ab5455fc6abb804f"
            | "922e1d0ee1e19a85"
            | "be6ce5d849d51127"
            | "6d7fe7745ab9c6d8"
            | "41d9434155880e8a"
    ) {
        tracing::info!(
            hash,
            replaced,
            fallback,
            memory,
            structures,
            "bench final stage"
        );
    }
}

#[derive(Default)]
struct Counts {
    draws: u64,
    dropped: u64,
    making: u64,
    unfocused: usize,
}

pub(super) struct Recorder {
    ready: PathBuf,
    target: usize,
    report: usize,
    first: usize,
    counts: Counts,
    armed: bool,
    samples: Vec<Vec<u32>>,
}

impl Recorder {
    pub(super) fn from_env() -> Option<Self> {
        let target = std::env::var("LARP_BENCH_WINDOWS").ok()?.parse().ok()?;
        let data = PathBuf::from(std::env::var_os("LARP_DATA_DIR")?);
        if !(1..=128).contains(&target) || !data.is_absolute() {
            return None;
        }
        Some(Self::new(data.join("bench.ready"), target))
    }

    fn new(ready: PathBuf, target: usize) -> Self {
        Self {
            ready,
            target,
            report: 0,
            first: 0,
            counts: Counts::default(),
            armed: false,
            samples: Vec::with_capacity(target),
        }
    }

    pub(super) fn present(&mut self, focused: bool) {
        self.counts.unfocused += usize::from(!focused);
    }

    pub(super) fn second(&mut self, draws: u64, dropped: u64, making: u64) {
        self.counts.draws += draws;
        self.counts.dropped += dropped;
        self.counts.making = self.counts.making.max(making);
    }

    pub(super) fn begin_report(&mut self, times: &[u32]) {
        self.report += 1;
        let counts = std::mem::take(&mut self.counts);
        let sample = if self.armed && self.samples.len() < self.target {
            // Meter sorts its buffer in place immediately after this call.
            self.samples.push(times.to_vec());
            self.samples.len()
        } else {
            0
        };
        tracing::info!(
            id = self.report,
            sample,
            first = self.first,
            count = times.len(),
            draws = counts.draws,
            dropped = counts.dropped,
            making = counts.making,
            unfocused = counts.unfocused,
            "bench begin"
        );
        self.first += times.len();
    }

    pub(super) fn end_report(&mut self) {
        tracing::info!(
            translated = FINAL[0].load(Relaxed),
            replaced = FINAL[1].load(Relaxed),
            fallback = FINAL[2].load(Relaxed),
            "bench built stages cumulative"
        );
        tracing::info!(id = self.report, "bench end");
        if !self.armed {
            self.armed = self.ready.is_file();
        } else if self.samples.len() == self.target && self.target != 0 {
            for (i, times) in self.samples.drain(..).enumerate() {
                for (chunk, values) in times.chunks(64).enumerate() {
                    tracing::info!(sample = i + 1, offset = chunk * 64, us = ?values, "bench intervals");
                }
            }
            tracing::info!(windows = self.target, "bench complete");
            self.target = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_pipeline_modes_are_disjoint() {
        assert_eq!(super::mode(false, false), 0);
        assert_eq!(super::mode(true, false), 1);
        assert_eq!(super::mode(false, true), 2);
    }

    #[test]
    fn only_complete_windows_after_arming_keep_title_order() {
        let mut r = Recorder::new(PathBuf::new(), 2);
        r.begin_report(&[1, 2]);
        r.armed = true;
        r.present(false);
        r.present(true);
        r.second(3, 1, 4);
        r.second(7, 0, 0);
        assert_eq!(
            (
                r.counts.draws,
                r.counts.dropped,
                r.counts.making,
                r.counts.unfocused
            ),
            (10, 1, 4, 1)
        );
        let mut times = [90, 10];
        r.begin_report(&times);
        times.sort_unstable();
        r.end_report();
        assert_eq!(r.counts.unfocused, 0);
        r.begin_report(&[50, 20]);
        assert_eq!(r.first, 6);
        assert_eq!(r.samples, [[90, 10], [50, 20]]);
        r.end_report();
        r.begin_report(&[100]);
        assert!(r.samples.is_empty());
    }
}
