//! Binary / grayscale morphology with square structuring elements (erode, dilate, open, close).

use purevision_core::{Gray8, Image, ImageView, Result, dispatch};

use crate::rows::for_each_band;

/// Morphological operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MorphOp {
    /// Local minimum: shrinks bright regions, removes small bright specks.
    Erode,
    /// Local maximum: grows bright regions, fills small dark holes.
    Dilate,
    /// Erode then dilate: removes bright noise smaller than the kernel, keeps object size.
    Open,
    /// Dilate then erode: fills dark gaps smaller than the kernel, keeps object size.
    Close,
}

/// Applies `op` with a `(2 * radius + 1)^2` square structuring element into `dst`.
///
/// The square kernel is separable, so each pass is a 1D min/max over contiguous rows
/// (vectorizes well). Pixels outside the image are ignored (equivalent to border replication).
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_imgproc::{MorphOp, morphology_into};
///
/// let mut mask = Image::<Gray8>::new(9, 9)?;
/// mask.row_mut(4)[4] = 255; // single-pixel speck
/// let mut out = Image::<Gray8>::new(9, 9)?;
/// morphology_into(mask.as_view(), &mut out, MorphOp::Open, 1)?;
/// assert!(out.as_raw_slice().iter().all(|&p| p == 0)); // speck removed
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn morphology_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    op: MorphOp,
    radius: usize,
) -> Result<()> {
    match op {
        MorphOp::Erode => min_max_into::<true>(src, dst, radius),
        MorphOp::Dilate => min_max_into::<false>(src, dst, radius),
        MorphOp::Open => {
            let mut mid = Image::<Gray8>::new(src.width(), src.height())?;
            min_max_into::<true>(src, &mut mid, radius)?;
            min_max_into::<false>(mid.as_view(), dst, radius)
        }
        MorphOp::Close => {
            let mut mid = Image::<Gray8>::new(src.width(), src.height())?;
            min_max_into::<false>(src, &mut mid, radius)?;
            min_max_into::<true>(mid.as_view(), dst, radius)
        }
    }
}

/// Allocates and applies a morphological operation. See [`morphology_into`].
pub fn morphology(src: ImageView<'_, Gray8>, op: MorphOp, radius: usize) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    morphology_into(src, &mut dst, op, radius)?;
    Ok(dst)
}

/// Erodes `src` with a `(2 * radius + 1)^2` square kernel.
pub fn erode(src: ImageView<'_, Gray8>, radius: usize) -> Result<Image<Gray8>> {
    morphology(src, MorphOp::Erode, radius)
}

/// Dilates `src` with a `(2 * radius + 1)^2` square kernel.
pub fn dilate(src: ImageView<'_, Gray8>, radius: usize) -> Result<Image<Gray8>> {
    morphology(src, MorphOp::Dilate, radius)
}

/// `MIN = true` erodes, `false` dilates (const generic so the inner loops vectorize).
fn min_max_into<const MIN: bool>(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    radius: usize,
) -> Result<()> {
    let (width, height) = (src.width(), src.height());
    dst.resize_or_alloc(width, height)?;
    let stride = dst.stride();
    let rx = radius.min(width - 1);

    // Each band runs the horizontal pass for its rows (plus `radius` above and below) into a
    // small scratch buffer, then the vertical pass over that buffer.
    // ponytail: O(radius) per pixel; switch to van Herk/Gil-Werman if large kernels matter.
    for_each_band(
        dst.as_raw_slice_mut(),
        stride,
        height,
        Vec::<u8>::new,
        |temp, y0, rows| {
            let y1 = y0 + rows.len().div_ceil(stride);
            let (lo, hi) = (y0.saturating_sub(radius), (y1 + radius).min(height));
            temp.resize((hi - lo) * width, 0);
            for (sy, trow) in (lo..hi).zip(temp.chunks_exact_mut(width)) {
                let srow = src.row(sy);
                trow.copy_from_slice(srow);
                // Fold in the source row shifted left and right by 1..=radius.
                for k in 1..=rx {
                    fold::<MIN>(&mut trow[..width - k], &srow[k..]);
                    fold::<MIN>(&mut trow[k..], &srow[..width - k]);
                }
            }
            for (y, drow) in (y0..y1).zip(rows.chunks_mut(stride)) {
                let drow = &mut drow[..width];
                let first = y.saturating_sub(radius);
                let last = (y + radius).min(height - 1);
                let row = |sy: usize| &temp[(sy - lo) * width..(sy - lo + 1) * width];
                drow.copy_from_slice(row(first));
                for sy in first + 1..=last {
                    fold::<MIN>(drow, row(sy));
                }
            }
        },
    );
    Ok(())
}

/// `acc[i] = min(acc[i], other[i])` (or `max` when `MIN` is false).
fn fold<const MIN: bool>(acc: &mut [u8], other: &[u8]) {
    dispatch(|| {
        for (a, &o) in acc.iter_mut().zip(other) {
            *a = if MIN { (*a).min(o) } else { (*a).max(o) };
        }
    });
}
