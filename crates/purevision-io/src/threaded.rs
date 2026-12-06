//! Background capture wrapper implementing latest-frame (drop-oldest) real-time semantics.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use purevision_core::{Frame, Result, VisionError};

use crate::FrameSource;

#[derive(Default)]
struct MailboxState {
    latest: Option<Frame>,
    closed: bool,
    last_error: Option<VisionError>,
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
    /// Spawns a background capture thread for an already-opened `source`.
    pub fn spawn<S>(source: S) -> Self
    where
        S: FrameSource + Send + 'static,
    {
        Self::spawn_with(move || Ok(source)).expect("an already-opened source cannot fail to open")
    }

    /// Opens the source **on the capture thread** via `open`, then starts capturing.
    ///
    /// Required for sources that are not `Send`, such as `CameraSource`
    /// (OS camera handles must stay on the thread that created them). Returns the error from
    /// `open` if the source could not be opened.
    pub fn spawn_with<S, F>(open: F) -> Result<Self>
    where
        S: FrameSource + 'static,
        F: FnOnce() -> Result<S> + Send + 'static,
    {
        let shared = Arc::new((Mutex::new(MailboxState::default()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicU64::new(0));

        let shared_bg = Arc::clone(&shared);
        let stop_bg = Arc::clone(&stop);
        let dropped_bg = Arc::clone(&dropped);
        let (opened_tx, opened_rx) = mpsc::sync_channel::<Result<()>>(1);

        let worker = thread::spawn(move || {
            let mut source = match open() {
                Ok(source) => {
                    let _ = opened_tx.send(Ok(()));
                    source
                }
                Err(err) => {
                    let _ = opened_tx.send(Err(err));
                    return;
                }
            };
            let (lock, cvar) = &*shared_bg;
            while !stop_bg.load(Ordering::Relaxed) {
                let next = source.next_frame();
                let mut guard = lock
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match next {
                    Ok(Some(frame)) => {
                        if guard.latest.replace(frame).is_some() {
                            dropped_bg.fetch_add(1, Ordering::Relaxed);
                        }
                        cvar.notify_one();
                        continue;
                    }
                    Ok(None) => {}
                    Err(err) => guard.last_error = Some(err),
                }
                guard.closed = true;
                cvar.notify_all();
                break;
            }
        });

        match opened_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                shared,
                stop,
                dropped,
                worker: Some(worker),
            }),
            Ok(Err(err)) => {
                let _ = worker.join();
                Err(err)
            }
            Err(_) => Err(VisionError::Io(
                "capture thread panicked while opening the source".into(),
            )),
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
            return Err(err);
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
            return Err(err);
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
