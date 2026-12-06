//! Row-parallel iteration helper shared by all operators.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::simd::PARALLEL_PIXEL_THRESHOLD;

/// Calls `f(scratch, y, row)` for the first `height` rows of `data` (each row is `stride` long,
/// the last one may be shorter). Runs on the Rayon pool when the `parallel` feature is enabled and
/// the image is large enough; `init` creates one scratch value per worker.
pub(crate) fn for_each_row<T, S, I, F>(data: &mut [T], stride: usize, height: usize, init: I, f: F)
where
    T: Send,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize, &mut [T]) + Sync + Send,
{
    #[cfg(feature = "parallel")]
    if stride * height >= PARALLEL_PIXEL_THRESHOLD {
        data.par_chunks_mut(stride)
            .take(height)
            .enumerate()
            .for_each_init(init, |s, (y, row)| f(s, y, row));
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = PARALLEL_PIXEL_THRESHOLD;

    let mut s = init();
    for (y, row) in data.chunks_mut(stride).take(height).enumerate() {
        f(&mut s, y, row);
    }
}
