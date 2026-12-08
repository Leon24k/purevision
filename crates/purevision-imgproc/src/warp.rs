//! Perspective (homography) image warping.

use purevision_core::{Homography, Image, ImageView, Pixel, Result, VisionError};

use crate::resize::Interpolation;
use crate::rows::for_each_row;

const ONE: u32 = 1 << 11;
const ONE_F: f64 = 2048.0;

/// Warps `src` by `h` (mapping source coordinates to destination coordinates) into a
/// `width` x `height` destination. Destination pixels whose pre-image falls outside `src` are `0`.
///
/// ```
/// use purevision_core::{Gray8, Homography, Image};
/// use purevision_imgproc::{Interpolation, warp_perspective_into};
///
/// let mut src = Image::<Gray8>::new(8, 8)?;
/// src.row_mut(2)[3] = 200;
/// let shift = Homography::from_rows([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]);
/// let mut dst = Image::<Gray8>::new(1, 1)?;
/// warp_perspective_into(src.as_view(), &mut dst, 8, 8, &shift, Interpolation::Nearest)?;
/// assert_eq!(dst.row(3)[5], 200); // (3, 2) moved by (+2, +1)
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn warp_perspective_into<P>(
    src: ImageView<'_, P>,
    dst: &mut Image<P>,
    width: usize,
    height: usize,
    h: &Homography,
    interpolation: Interpolation,
) -> Result<()>
where
    P: Pixel<Subpixel = u8>,
{
    let inv = h.inverse().ok_or(VisionError::InvalidParameter {
        name: "h",
        reason: "homography is singular",
    })?;
    dst.resize_or_alloc(width, height)?;
    let (sw, sh) = (src.width() as f64, src.height() as f64);
    let ch = P::CHANNELS;
    let m = inv.m;
    let stride = dst.stride();

    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || vec![(0.0_f64, 0.0_f64); width],
        |coords, y, drow| {
            let yf = y as f64;
            // Row-constant parts of the projective transform.
            let (bx, by, bw) = (
                m[0][1] * yf + m[0][2],
                m[1][1] * yf + m[1][2],
                m[2][1] * yf + m[2][2],
            );
            // Pass 1: source coordinates for the whole row (branch-free, vectorizes).
            for (x, c) in coords.iter_mut().enumerate() {
                let xf = x as f64;
                let inv_w = 1.0 / (m[2][0] * xf + bw);
                *c = ((m[0][0] * xf + bx) * inv_w, (m[1][0] * xf + by) * inv_w);
            }
            // Pass 2: sample.
            for (out, &(sx, sy)) in drow[..width * ch].chunks_exact_mut(ch).zip(coords.iter()) {
                // `!(..)` also rejects NaN from points at infinity.
                if !(sx > -0.5 && sy > -0.5 && sx < sw - 0.5 && sy < sh - 0.5) {
                    out.fill(0);
                    continue;
                }
                match interpolation {
                    Interpolation::Nearest => {
                        let px = src.pixel((sx + 0.5) as usize, (sy + 0.5) as usize);
                        out.copy_from_slice(px);
                    }
                    Interpolation::Bilinear => {
                        let (sx, sy) = (sx.max(0.0), sy.max(0.0));
                        let (x0, y0) = (sx as usize, sy as usize);
                        let x1 = (x0 + 1).min(src.width() - 1);
                        let y1 = (y0 + 1).min(src.height() - 1);
                        // Q11 weights; blends fit u32 (see `resize_into`).
                        let fx = ((sx - x0 as f64) * ONE_F + 0.5) as u32;
                        let fy = ((sy - y0 as f64) * ONE_F + 0.5) as u32;
                        let (p00, p10) = (src.pixel(x0, y0), src.pixel(x1, y0));
                        let (p01, p11) = (src.pixel(x0, y1), src.pixel(x1, y1));
                        for c in 0..ch {
                            let top = u32::from(p00[c]) * (ONE - fx) + u32::from(p10[c]) * fx;
                            let bot = u32::from(p01[c]) * (ONE - fx) + u32::from(p11[c]) * fx;
                            out[c] = ((top * (ONE - fy) + bot * fy + (1 << 21)) >> 22) as u8;
                        }
                    }
                }
            }
        },
    );
    Ok(())
}

/// Allocates and warps `src`. See [`warp_perspective_into`].
pub fn warp_perspective<P>(
    src: ImageView<'_, P>,
    width: usize,
    height: usize,
    h: &Homography,
    interpolation: Interpolation,
) -> Result<Image<P>>
where
    P: Pixel<Subpixel = u8>,
{
    let mut dst = Image::<P>::new(width, height)?;
    warp_perspective_into(src, &mut dst, width, height, h, interpolation)?;
    Ok(dst)
}
