//! Row-parallel iteration helper shared by all operators.

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Minimum pixel count before engaging Rayon row parallelism.
#[cfg(feature = "parallel")]
const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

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
    if stride * height >= PARALLEL_PIXEL_THRESHOLD && rayon::current_num_threads() > 1 {
        // Bands of rows (a few per worker) instead of one task per row: per-task overhead and
        // per-task `init` scratch allocations otherwise dominate on 640x480-sized images.
        let band = height.div_ceil(rayon::current_num_threads() * 4).max(1);
        let len = (stride * height).min(data.len());
        data[..len]
            .par_chunks_mut(stride * band)
            .enumerate()
            .for_each(|(b, rows)| {
                let mut s = init();
                for (i, row) in rows.chunks_mut(stride).enumerate() {
                    f(&mut s, b * band + i, row);
                }
            });
        return;
    }

    let mut s = init();
    for (y, row) in data.chunks_mut(stride).take(height).enumerate() {
        f(&mut s, y, row);
    }
}
