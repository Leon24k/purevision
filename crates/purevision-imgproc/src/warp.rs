//! Perspective (homography) image warping.

use purevision_core::{Homography, Image, ImageView, Pixel, Result, VisionError, dispatch};

use crate::resize::Interpolation;
use crate::rows::for_each_row;

const ONE: u32 = 1 << 11;
const ONE_F: f32 = 2048.0;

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
    let ch = P::CHANNELS;
    // f32 is ample here: source coordinates are accurate to ~1e-4 px at image sizes up to 4096.
    let m = inv.normalized().m.map(|r| r.map(|v| v as f32));
    let stride = dst.stride();

    let (sw, sh) = (src.width() as f32, src.height() as f32);
    // Destination x as floats: an integer-to-float conversion inside the loop blocks vectorization.
    let ramp: Vec<f32> = (0..width).map(|x| x as f32).collect();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || (vec![0_u32; width], vec![0_u32; width]),
        |(xs, ys), y, drow| {
            project_row(xs, ys, &ramp, &m, y as f32, sw, sh);
            let drow = &mut drow[..width * ch];
            match interpolation {
                Interpolation::Nearest => sample_nearest(drow, src, xs, ys),
                Interpolation::Bilinear => sample_bilinear(drow, src, xs, ys),
            }
        },
    );
    Ok(())
}

/// Marks a destination pixel whose pre-image is outside the source.
pub(crate) const OUTSIDE: u32 = u32::MAX;

/// Source coordinates of every destination pixel of row `y` as Q11 fixed point (clamped to
/// `>= 0`), or [`OUTSIDE`] in `xs`. Branch-free so it vectorizes.
#[allow(clippy::needless_bitwise_bool)] // `&` keeps the loop branch-free
fn project_row(
    xs: &mut [u32],
    ys: &mut [u32],
    ramp: &[f32],
    m: &[[f32; 3]; 3],
    y: f32,
    sw: f32,
    sh: f32,
) {
    // Adding 2^23 to a float in `0..2^23` leaves its rounded value in the mantissa bits: a
    // float-to-int conversion that vectorizes (a saturating `as` cast does not). Q11 coordinates
    // stay below 2^23 up to 4096 px; larger images use the plain cast.
    const MAGIC: f32 = 8_388_608.0;
    let fast = sw <= 4096.0 && sh <= 4096.0;
    let (bx, by, bw) = (
        m[0][1] * y + m[0][2],
        m[1][1] * y + m[1][2],
        m[2][1] * y + m[2][2],
    );
    // One loop per conversion so the fast one has no saturating cast in its body.
    let row = |to_q11: fn(f32) -> u32, xs: &mut [u32], ys: &mut [u32]| {
        for ((qx, qy), &x) in xs.iter_mut().zip(ys.iter_mut()).zip(ramp) {
            let inv_w = 1.0 / (m[2][0] * x + bw);
            let sx = (m[0][0] * x + bx) * inv_w;
            let sy = (m[1][0] * x + by) * inv_w;
            // Written so that NaN (points at infinity) counts as outside.
            let inside = (sx > -0.5) & (sy > -0.5) & (sx < sw - 0.5) & (sy < sh - 0.5);
            let ix = to_q11(sx.max(0.0) * ONE_F);
            *qx = if inside { ix } else { OUTSIDE };
            *qy = to_q11(sy.max(0.0) * ONE_F);
        }
    };
    if fast {
        dispatch(|| row(|v| (v + MAGIC).to_bits() & 0x7F_FFFF, xs, ys));
    } else {
        dispatch(|| row(|v| (v + 0.5) as u32, xs, ys));
    }
}

/// Division-free affine row projection (`m[2] = [0, 0, 1]`), branch-free so it vectorizes.
#[allow(clippy::needless_bitwise_bool)]
fn project_affine_row(
    xs: &mut [u32],
    ys: &mut [u32],
    ramp: &[f32],
    m: &[[f32; 3]; 2],
    y: f32,
    sw: f32,
    sh: f32,
) {
    const MAGIC: f32 = 8_388_608.0;
    let fast = sw <= 4096.0 && sh <= 4096.0;
    let (bx, by) = (m[0][1] * y + m[0][2], m[1][1] * y + m[1][2]);
    let row = |to_q11: fn(f32) -> u32, xs: &mut [u32], ys: &mut [u32]| {
        for ((qx, qy), &x) in xs.iter_mut().zip(ys.iter_mut()).zip(ramp) {
            let sx = m[0][0] * x + bx;
            let sy = m[1][0] * x + by;
            let inside = (sx > -0.5) & (sy > -0.5) & (sx < sw - 0.5) & (sy < sh - 0.5);
            let ix = to_q11(sx.max(0.0) * ONE_F);
            *qx = if inside { ix } else { OUTSIDE };
            *qy = to_q11(sy.max(0.0) * ONE_F);
        }
    };
    if fast {
        dispatch(|| row(|v| (v + MAGIC).to_bits() & 0x7F_FFFF, xs, ys));
    } else {
        dispatch(|| row(|v| (v + 0.5) as u32, xs, ys));
    }
}

pub(crate) fn sample_nearest<P>(drow: &mut [u8], src: ImageView<'_, P>, xs: &[u32], ys: &[u32])
where
    P: Pixel<Subpixel = u8>,
{
    let half = ONE / 2;
    let coords = xs.iter().zip(ys);
    for (out, (&qx, &qy)) in drow.chunks_exact_mut(P::CHANNELS).zip(coords) {
        if qx == OUTSIDE {
            out.fill(0);
        } else {
            let (x, y) = (((qx + half) >> 11) as usize, ((qy + half) >> 11) as usize);
            out.copy_from_slice(src.pixel(x.min(src.width() - 1), y.min(src.height() - 1)));
        }
    }
}

pub(crate) fn sample_bilinear<P>(drow: &mut [u8], src: ImageView<'_, P>, xs: &[u32], ys: &[u32])
where
    P: Pixel<Subpixel = u8>,
{
    let ch = P::CHANNELS;
    let (max_x, max_y) = (src.width() - 1, src.height() - 1);

    // Specialized 1-channel fast path with scanline row caching (avoids per-pixel row slicing and
    // redundant bounds checks when `y0` stays constant along tilted/undistorted scanlines).
    if ch == 1 {
        let mut cached_y0 = 0_usize;
        let mut r0 = src.row(0);
        let mut r1 = src.row(1.min(max_y));
        for (out, (&qx, &qy)) in drow.iter_mut().zip(xs.iter().zip(ys)) {
            if qx == OUTSIDE {
                *out = 0;
                continue;
            }
            let x0 = ((qx >> 11) as usize).min(max_x);
            let y0 = ((qy >> 11) as usize).min(max_y);
            if y0 != cached_y0 {
                cached_y0 = y0;
                r0 = src.row(y0);
                r1 = src.row((y0 + 1).min(max_y));
            }
            let fx = (qx & (ONE - 1)) as i32;
            let fy = (qy & (ONE - 1)) as i32;
            let (p00, p10, p01, p11) = if x0 < max_x {
                let s0 = &r0[x0..x0 + 2];
                let s1 = &r1[x0..x0 + 2];
                (
                    i32::from(s0[0]),
                    i32::from(s0[1]),
                    i32::from(s1[0]),
                    i32::from(s1[1]),
                )
            } else {
                (
                    i32::from(r0[x0]),
                    i32::from(r0[x0]),
                    i32::from(r1[x0]),
                    i32::from(r1[x0]),
                )
            };
            let top = (p00 << 11) + (p10 - p00) * fx;
            let bot = (p01 << 11) + (p11 - p01) * fx;
            *out = (((top << 11) + (bot - top) * fy + (1 << 21)) >> 22) as u8;
        }
        return;
    }

    let mut cached_y0 = 0_usize;
    let mut r0 = src.row(0);
    let mut r1 = src.row(1.min(max_y));
    let coords = xs.iter().zip(ys);
    for (out, (&qx, &qy)) in drow.chunks_exact_mut(ch).zip(coords) {
        if qx == OUTSIDE {
            out.fill(0);
            continue;
        }
        // Q11 weights; blends fit u32 (see `resize_into`).
        let (x0, y0) = (
            ((qx >> 11) as usize).min(max_x),
            ((qy >> 11) as usize).min(max_y),
        );
        if y0 != cached_y0 {
            cached_y0 = y0;
            r0 = src.row(y0);
            r1 = src.row((y0 + 1).min(max_y));
        }
        let (fx, fy) = ((qx & (ONE - 1)) as i32, (qy & (ONE - 1)) as i32);
        let (a, b) = (x0 * ch, (x0 + 1).min(max_x) * ch);
        for c in 0..ch {
            // `a + (b - a) * f` form: three multiplies per subpixel instead of six.
            let (p00, p10) = (i32::from(r0[a + c]), i32::from(r0[b + c]));
            let (p01, p11) = (i32::from(r1[a + c]), i32::from(r1[b + c]));
            let top = (p00 << 11) + (p10 - p00) * fx;
            let bot = (p01 << 11) + (p11 - p01) * fx;
            out[c] = (((top << 11) + (bot - top) * fy + (1 << 21)) >> 22) as u8;
        }
    }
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

/// Warps `src` by the 2x3 affine matrix `m` (mapping source to destination coordinates) into a
/// `width` x `height` destination. Build `m` with [`Homography::rotation`] or by hand; see
/// [`warp_perspective_into`] for border behavior.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_imgproc::{Interpolation, warp_affine};
///
/// let mut src = Image::<Gray8>::new(8, 8)?;
/// src.row_mut(2)[3] = 200;
/// let shift = [[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]];
/// let dst = warp_affine(src.as_view(), 8, 8, &shift, Interpolation::Nearest)?;
/// assert_eq!(dst.row(3)[5], 200);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn warp_affine_into<P>(
    src: ImageView<'_, P>,
    dst: &mut Image<P>,
    width: usize,
    height: usize,
    m: &[[f64; 3]; 2],
    interpolation: Interpolation,
) -> Result<()>
where
    P: Pixel<Subpixel = u8>,
{
    let h = Homography::from_affine(*m);
    let inv = h.inverse().ok_or(VisionError::InvalidParameter {
        name: "m",
        reason: "affine matrix is singular",
    })?;
    dst.resize_or_alloc(width, height)?;
    let ch = P::CHANNELS;
    let inv_n = inv.normalized().m;
    let inv_aff = [
        [inv_n[0][0] as f32, inv_n[0][1] as f32, inv_n[0][2] as f32],
        [inv_n[1][0] as f32, inv_n[1][1] as f32, inv_n[1][2] as f32],
    ];
    let stride = dst.stride();
    let (sw, sh) = (src.width() as f32, src.height() as f32);
    let ramp: Vec<f32> = (0..width).map(|x| x as f32).collect();

    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || (vec![0_u32; width], vec![0_u32; width]),
        |(xs, ys), y, drow| {
            project_affine_row(xs, ys, &ramp, &inv_aff, y as f32, sw, sh);
            let drow = &mut drow[..width * ch];
            match interpolation {
                Interpolation::Nearest => sample_nearest(drow, src, xs, ys),
                Interpolation::Bilinear => sample_bilinear(drow, src, xs, ys),
            }
        },
    );
    Ok(())
}

/// Allocates and warps `src`. See [`warp_affine_into`].
pub fn warp_affine<P>(
    src: ImageView<'_, P>,
    width: usize,
    height: usize,
    m: &[[f64; 3]; 2],
    interpolation: Interpolation,
) -> Result<Image<P>>
where
    P: Pixel<Subpixel = u8>,
{
    let mut dst = Image::<P>::new(width, height)?;
    warp_affine_into(src, &mut dst, width, height, m, interpolation)?;
    Ok(dst)
}
