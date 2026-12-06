//! Binary / grayscale morphology with square structuring elements (erode, dilate, open, close).

use purevision_core::{Gray8, Image, ImageView, Result};

use crate::rows::for_each_row;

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
    let op = |a: u8, b: u8| if MIN { a.min(b) } else { a.max(b) };
    let (width, height) = (src.width(), src.height());
    dst.resize_or_alloc(width, height)?;

    // Horizontal pass: fold in the source row shifted left and right by 1..=radius.
    // ponytail: O(radius) per pixel; switch to van Herk/Gil-Werman if large kernels matter.
    let mut temp = vec![0_u8; width * height];
    for_each_row(
        &mut temp,
        width,
        height,
        || (),
        |(), y, trow| {
            let srow = src.row(y);
            trow.copy_from_slice(srow);
            for k in 1..=radius.min(width - 1) {
                for (t, &s) in trow[..width - k].iter_mut().zip(&srow[k..]) {
                    *t = op(*t, s);
                }
                for (t, &s) in trow[k..].iter_mut().zip(&srow[..width - k]) {
                    *t = op(*t, s);
                }
            }
        },
    );

    // Vertical pass: combine the rows y-radius..=y+radius of the horizontal result.
    let stride = dst.stride();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || (),
        |(), y, drow| {
            let drow = &mut drow[..width];
            let lo = y.saturating_sub(radius);
            let hi = (y + radius).min(height - 1);
            drow.copy_from_slice(&temp[lo * width..(lo + 1) * width]);
            for sy in (lo + 1)..=hi {
                for (d, &t) in drow.iter_mut().zip(&temp[sy * width..(sy + 1) * width]) {
                    *d = op(*d, t);
                }
            }
        },
    );
    Ok(())
}
