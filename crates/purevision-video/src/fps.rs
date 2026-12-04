//! Rolling-window FPS and frame latency telemetry for real-time vision loops.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Tracks rolling frames-per-second (FPS) and frame latency over a sliding window.
#[derive(Debug, Clone)]
pub struct FpsMeter {
    window: usize,
    stamps: VecDeque<Instant>,
}

impl FpsMeter {
    /// Creates a new `FpsMeter` averaging over the most recent `window` frames.
    pub fn new(window: usize) -> Self {
        let cap = window.max(2);
        Self {
            window: cap,
            stamps: VecDeque::with_capacity(cap + 1),
        }
    }

    /// Records the completion of a frame and returns the current rolling FPS.
    pub fn tick(&mut self) -> f64 {
        let now = Instant::now();
        self.stamps.push_back(now);
        while self.stamps.len() > self.window {
            self.stamps.pop_front();
        }
        self.fps()
    }

    /// Current rolling FPS (`0.0` until at least 2 frames have been ticked).
    pub fn fps(&self) -> f64 {
        if self.stamps.len() < 2 {
            return 0.0;
        }
        let elapsed = self
            .stamps
            .back()
            .unwrap()
            .saturating_duration_since(*self.stamps.front().unwrap());
        let secs = elapsed.as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            ((self.stamps.len() - 1) as f64) / secs
        }
    }

    /// Average duration per frame over the rolling window.
    pub fn avg_frame_time(&self) -> Duration {
        let fps = self.fps();
        if fps <= 0.0 {
            Duration::ZERO
        } else {
            Duration::from_secs_f64(1.0 / fps)
        }
    }
}

impl Default for FpsMeter {
    fn default() -> Self {
        Self::new(30)
    }
}
