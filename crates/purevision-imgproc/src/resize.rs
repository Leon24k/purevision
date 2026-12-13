//! Image resizing (nearest-neighbor and bilinear) for any 8-bit pixel type.

use purevision_core::{Image, ImageView, Pixel, Result, VisionError, dispatch};

use crate::rows::for_each_row;

/// Fixed-point one for bilinear weights (Q11, like `OpenCV`).
const ONE: u32 = 1 << 11;

/// Resampling filter used by [`resize_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Interpolation {
    /// Nearest neighbor: fastest, blocky.
    Nearest,
    /// Bilinear: smooth; for downscaling by more than 2x, blur first (or use a pyramid) to avoid aliasing.
    #[default]
    Bilinear,
}

/// Resizes `src` to `width` x `height` into `dst` (resized as needed) using pixel-center alignment.
///
/// ```
/// use purevision_core::{Image, Rgb8};
/// use purevision_imgproc::{Interpolation, resize_into};
///
/// let mut src = Image::<Rgb8>::new(64, 48)?;
/// src.fill(&[10, 20, 30]);
/// let mut dst = Image::<Rgb8>::new(1, 1)?;
/// resize_into(src.as_view(), &mut dst, 32, 24, Interpolation::Bilinear)?;
/// assert_eq!((dst.width(), dst.height()), (32, 24));
/// assert_eq!(&dst.row(0)[..3], &[10, 20, 30]);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn resize_into<P>(
    src: ImageView<'_, P>,
    dst: &mut Image<P>,
    width: usize,
    height: usize,
    interpolation: Interpolation,
) -> Result<()>
where
    P: Pixel<Subpixel = u8>,
{
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidDimensions { width, height });
    }
    let (sw, sh) = (src.width(), src.height());
    let (scale_x, scale_y) = (sw as f32 / width as f32, sh as f32 / height as f32);
    let ch = P::CHANNELS;

    // Source sample position of a destination pixel center: (index0, index1, Q11 weight of index1).
    let map = |d: usize, scale: f32, len: usize| -> (usize, usize, u32) {
        match interpolation {
            Interpolation::Nearest => {
                let s = (((d as f32 + 0.5) * scale) as usize).min(len - 1);
                (s, s, 0)
            }
            Interpolation::Bilinear => {
                let s = ((d as f32 + 0.5) * scale - 0.5).max(0.0);
                let i0 = (s as usize).min(len - 1);
                let w = ((s - i0 as f32) * ONE as f32 + 0.5) as u32;
                (i0, (i0 + 1).min(len - 1), w.min(ONE))
            }
        }
    };
    // Column taps as byte offsets so the inner loop does no index multiplication.
    let cols: Vec<_> = (0..width)
        .map(|dx| {
            let (x0, x1, w) = map(dx, scale_x, sw);
            ((x0 * ch) as u32, (x1 * ch) as u32, w)
        })
        .collect();

    dst.resize_or_alloc(width, height)?;
    let stride = dst.stride();

    // Exact 2x bilinear downscale samples the middle of each 2x2 block: a plain average.
    if interpolation == Interpolation::Bilinear && ch == 1 && sw == 2 * width && sh == 2 * height {
        // About 10 microseconds of work at 640x480: cheaper than waking the thread pool.
        for dy in 0..height {
            average_2x2(dst.row_mut(dy), src.row(2 * dy), src.row(2 * dy + 1));
        }
        return Ok(());
    }

    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || RowCache::new(width * ch),
        |cache, dy, drow| {
            let (y0, y1, fy) = map(dy, scale_y, sh);
            // Consecutive output rows usually share a source row: reuse its horizontal pass.
            if cache.bot_y == Some(y0) {
                std::mem::swap(&mut cache.top, &mut cache.bot);
                (cache.top_y, cache.bot_y) = (cache.bot_y, cache.top_y);
            }
            if cache.top_y != Some(y0) {
                blend_columns::<P>(&mut cache.top, src.row(y0), &cols);
                cache.top_y = Some(y0);
            }
            if cache.bot_y != Some(y1) {
                blend_columns::<P>(&mut cache.bot, src.row(y1), &cols);
                cache.bot_y = Some(y1);
            }
            blend_rows(&mut drow[..width * ch], &cache.top, &cache.bot, fy);
        },
    );
    Ok(())
}

/// Horizontally blended source rows kept between output rows (per worker).
struct RowCache {
    top: Vec<u32>,
    bot: Vec<u32>,
    top_y: Option<usize>,
    bot_y: Option<usize>,
}

impl RowCache {
    fn new(len: usize) -> Self {
        Self {
            top: vec![0; len],
            bot: vec![0; len],
            top_y: None,
            bot_y: None,
        }
    }
}

/// `dst[x] = round(mean of the 2x2 block)`; identical to the general Q11 path at scale 2.
fn average_2x2(dst: &mut [u8], r0: &[u8], r1: &[u8]) {
    dispatch(|| {
        for ((d, a), b) in dst
            .iter_mut()
            .zip(r0.as_chunks::<2>().0)
            .zip(r1.as_chunks::<2>().0)
        {
            let sum = u16::from(a[0]) + u16::from(a[1]) + u16::from(b[0]) + u16::from(b[1]);
            *d = ((sum + 2) >> 2) as u8;
        }
    });
}

/// Horizontal pass: Q11 blend of the two source taps of every output column. Generic over the
/// pixel type so the channel count is a compile-time constant.
fn blend_columns<P: Pixel>(out: &mut [u32], row: &[u8], cols: &[(u32, u32, u32)]) {
    let ch = P::CHANNELS;
    for (o, &(x0, x1, fx)) in out.chunks_exact_mut(ch).zip(cols) {
        let (a, b) = (&row[x0 as usize..][..ch], &row[x1 as usize..][..ch]);
        for c in 0..ch {
            o[c] = u32::from(a[c]) * (ONE - fx) + u32::from(b[c]) * fx;
        }
    }
}

/// Vertical pass: Q11 blend of two horizontally blended rows (Q22 total, fits u32).
fn blend_rows(dst: &mut [u8], top: &[u32], bot: &[u32], fy: u32) {
    dispatch(|| {
        for ((d, &t), &b) in dst.iter_mut().zip(top).zip(bot) {
            *d = ((t * (ONE - fy) + b * fy + (1 << 21)) >> 22) as u8;
        }
    });
}

/// Allocates and resizes `src`. See [`resize_into`].
pub fn resize<P>(
    src: ImageView<'_, P>,
    width: usize,
    height: usize,
    interpolation: Interpolation,
) -> Result<Image<P>>
where
    P: Pixel<Subpixel = u8>,
{
    let mut dst = Image::<P>::new(width, height)?;
    resize_into(src, &mut dst, width, height, interpolation)?;
    Ok(dst)
}
