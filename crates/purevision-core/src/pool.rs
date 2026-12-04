//! Thread-safe byte buffer pool for allocation-free real-time frame pipelines.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

/// A thread-safe pool of reusable `Vec<u8>` buffers.
///
/// Use this in capture and processing loops to avoid per-frame heap allocations at 30–120+ FPS.
#[derive(Debug, Clone)]
pub struct BufferPool {
    inner: Arc<Mutex<Vec<Vec<u8>>>>,
    max_cached: usize,
}

impl BufferPool {
    /// Creates a new `BufferPool` retaining up to `max_cached` idle buffers.
    pub fn new(max_cached: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Vec::with_capacity(max_cached))),
            max_cached,
        }
    }

    /// Acquires a buffer resized to `len` bytes (zero-filled if grown).
    pub fn acquire(&self, len: usize) -> PooledBuffer {
        let mut buf = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .iter()
                .position(|b| b.capacity() >= len)
                .map(|idx| guard.swap_remove(idx))
                .or_else(|| guard.pop())
                .unwrap_or_else(|| Vec::with_capacity(len))
        };
        buf.resize(len, 0);
        PooledBuffer {
            buf: Some(buf),
            pool: self.clone(),
        }
    }

    /// Returns a raw `Vec<u8>` back to the pool for reuse.
    pub fn release(&self, mut buf: Vec<u8>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() < self.max_cached {
            buf.clear();
            guard.push(buf);
        }
    }

    /// Number of currently cached idle buffers.
    pub fn cached_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// RAII handle to a buffer checked out from a [`BufferPool`].
///
/// Automatically returns its backing allocation to the pool on [`Drop`] unless taken via [`PooledBuffer::into_vec`].
#[derive(Debug)]
pub struct PooledBuffer {
    buf: Option<Vec<u8>>,
    pool: BufferPool,
}

impl PooledBuffer {
    /// Detaches the underlying `Vec<u8>` from automatic pool return (for example, to move into a [`crate::Frame`]).
    #[inline]
    pub fn into_vec(mut self) -> Vec<u8> {
        self.buf.take().unwrap_or_default()
    }
}

impl Deref for PooledBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.buf.as_deref().unwrap_or(&[])
    }
}

impl DerefMut for PooledBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_deref_mut().unwrap_or(&mut [])
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.release(buf);
        }
    }
}
