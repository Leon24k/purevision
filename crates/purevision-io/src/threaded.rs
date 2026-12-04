//! Background capture wrapper implementing latest-frame (drop-oldest) real-time semantics.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use purevision_core::{Frame, Result, VisionError};

use crate::FrameSource;

#[derive(Default)]
struct MailboxState {
    latest: Option<Frame>,
    closed: bool,
    last_error: Option<String>,
}

/// Runs any [`FrameSource`] on a dedicated background thread and always hands the consumer
/// the **most recent** frame, dropping stale intermediate frames rather than accumulating lag.
pub struct LatestFrameCapture {
    shared: Arc<(Mutex<MailboxState>, Condvar)>,
    stop: Arc<AtomicBool>,
    dropped: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
}

impl LatestFrameCapture {
    /// Spawns a background capture thread for `source`.
    pub fn spawn<S>(mut source: S) -> Self
    where
        S: FrameSource + Send + 'static,
    {
        let shared = Arc::new((Mutex::new(MailboxState::default()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicU64::new(0));

        let shared_bg = Arc::clone(&shared);
        let stop_bg = Arc::clone(&stop);
        let dropped_bg = Arc::clone(&dropped);

        let worker = thread::spawn(move || {
            let (lock, cvar) = &*shared_bg;
            while !stop_bg.load(Ordering::Relaxed) {
                match source.next_frame() {
                    Ok(Some(frame)) => {
                        let mut guard = lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if guard.latest.replace(frame).is_some() {
                            dropped_bg.fetch_add(1, Ordering::Relaxed);
                        }
                        cvar.notify_one();
                    }
                    Ok(None) => {
                        let mut guard = lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.closed = true;
                        cvar.notify_all();
                        break;
                    }
                    Err(err) => {
                        let mut guard = lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.last_error = Some(err.to_string());
                        guard.closed = true;
                        cvar.notify_all();
                        break;
                    }
                }
            }
        });

        Self {
            shared,
            stop,
            dropped,
            worker: Some(worker),
        }
    }

    /// Waits up to `timeout` for the latest captured frame.
    ///
    /// Returns `Ok(Some(frame))` when a frame is ready, or `Ok(None)` on timeout / EOF.
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<Frame>> {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(frame) = guard.latest.take() {
            return Ok(Some(frame));
        }
        if let Some(err) = guard.last_error.take() {
            return Err(VisionError::Io(err));
        }
        if guard.closed {
            return Ok(None);
        }

        let (mut guard, _) = cvar
            .wait_timeout_while(guard, timeout, |st| st.latest.is_none() && !st.closed)
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(frame) = guard.latest.take() {
            return Ok(Some(frame));
        }
        if let Some(err) = guard.last_error.take() {
            return Err(VisionError::Io(err));
        }
        Ok(None)
    }

    /// Total number of stale frames dropped because the consumer was slower than the producer.
    #[inline]
    pub fn dropped_frames(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Signals the background capture thread to stop and joins it.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.closed = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for LatestFrameCapture {
    fn drop(&mut self) {
        self.stop();
    }
}
