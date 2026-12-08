//! Image resizing (nearest-neighbor and bilinear) for any 8-bit pixel type.

use purevision_core::{Image, ImageView, Pixel, Result, VisionError};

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
            (x0 * ch, x1 * ch, w)
        })
        .collect();

    dst.resize_or_alloc(width, height)?;
    let stride = dst.stride();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || (),
        |(), dy, drow| {
            let (y0, y1, fy) = map(dy, scale_y, sh);
            let (r0, r1) = (src.row(y0), src.row(y1));
            for (d, &(x0, x1, fx)) in drow[..width * ch].chunks_exact_mut(ch).zip(&cols) {
                let (a0, a1) = (&r0[x0..x0 + ch], &r0[x1..x1 + ch]);
                let (b0, b1) = (&r1[x0..x0 + ch], &r1[x1..x1 + ch]);
                for c in 0..ch {
                    // Q11 horizontal blends (<= 255 << 11), then a Q22 vertical blend: fits u32.
                    let top = u32::from(a0[c]) * (ONE - fx) + u32::from(a1[c]) * fx;
                    let bot = u32::from(b0[c]) * (ONE - fx) + u32::from(b1[c]) * fx;
                    d[c] = ((top * (ONE - fy) + bot * fy + (1 << 21)) >> 22) as u8;
                }
            }
        },
    );
    Ok(())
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
