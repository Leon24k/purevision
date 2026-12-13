//! Separable Gaussian blur, fast box blur, and Sobel gradient operators.

use purevision_core::{Gray8, GrayF32, Image, ImageView, Result, VisionError, dispatch};

use crate::rows::{for_each_band, for_each_row};

/// Builds a normalized 1D symmetric Gaussian kernel for the given `sigma`.
pub fn gaussian_kernel_1d(sigma: f32) -> Result<Vec<f32>> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(VisionError::InvalidParameter {
            name: "sigma",
            reason: "must be finite and > 0.0",
        });
    }
    let radius = (sigma * 3.0).ceil().max(1.0) as usize;
    let size = radius * 2 + 1;
    let mut kernel = vec![0.0_f32; size];
    let inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0_f32;

    for (i, slot) in kernel.iter_mut().enumerate() {
        let d = (i as isize - radius as isize) as f32;
        let w = (-d * d * inv_two_sigma_sq).exp();
        *slot = w;
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    Ok(kernel)
}

/// Applies a separable Gaussian blur to `src` and writes the result into `dst`.
///
/// Q8 fixed-point separable filter (auto-vectorized 16/32-bit lanes) with optional `rayon` row
/// parallelism. Borders are replicated.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_imgproc::gaussian_blur_into;
///
/// let mut src = Image::<Gray8>::new(32, 32)?;
/// src.fill(&[100]);
/// let mut dst = Image::<Gray8>::new(1, 1)?; // resized automatically
/// gaussian_blur_into(src.as_view(), &mut dst, 1.4)?;
/// assert_eq!(dst.row(16)[16], 100);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn gaussian_blur_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    sigma: f32,
) -> Result<()> {
    let kernel = fixed_point_kernel(&gaussian_kernel_1d(sigma)?);
    let radius = kernel.len() / 2;
    let width = src.width();
    let height = src.height();
    dst.resize_or_alloc(width, height)?;

    // Q8 fixed point (weights sum to 256), like OpenCV's 8-bit path. Everything stays in u16
    // lanes: the horizontal pass keeps `sum(w * p) <= 256 * 255`, and the vertical pass uses the
    // high half of a 16x16 multiply (`pmulhuw`), which SSE2 has while it lacks a 32-bit multiply.
    // Each band filters its own rows (plus `radius` above and below) into a small scratch buffer.
    // Vertical weights for `add_mulhi`: the center tap as `w << 8`, mirrored taps as `w << 9`
    // because they multiply the rounded average of the two rows.
    let side: Vec<u16> = kernel[..radius].iter().map(|&w| w << 9).collect();
    let center = (u32::from(kernel[radius]) << 8).min(u32::from(u16::MAX)) as u16;
    let stride = dst.stride();
    for_each_band(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || {
            (
                vec![0_u16; width + 2 * radius],
                Vec::<u16>::new(),
                vec![0_u16; width],
            )
        },
        |(padded, temp, acc), y0, rows| {
            let y1 = y0 + rows.len().div_ceil(stride);
            let (lo, hi) = (y0.saturating_sub(radius), (y1 + radius).min(height));
            temp.resize((hi - lo) * width, 0);
            for (sy, trow) in (lo..hi).zip(temp.chunks_exact_mut(width)) {
                let srow = src.row(sy);
                let (left, rest) = padded.split_at_mut(radius);
                let (mid, right) = rest.split_at_mut(width);
                left.fill(u16::from(srow[0]));
                right.fill(u16::from(srow[width - 1]));
                for (p, &v) in mid.iter_mut().zip(srow) {
                    *p = u16::from(v);
                }
                // Symmetric kernel: fold mirrored taps, halving the multiplies.
                let center = kernel[radius];
                for (t, &p) in trow.iter_mut().zip(&padded[radius..]) {
                    *t = center * p;
                }
                for (k, &kw) in kernel[..radius].iter().enumerate() {
                    let (a, b) = (&padded[k..k + width], &padded[2 * radius - k..][..width]);
                    add_scaled_pair(trow, a, b, kw);
                }
            }
            for (y, drow) in (y0..y1).zip(rows.chunks_mut(stride)) {
                let row = |o: isize| {
                    let sy = clamp_index(y as isize + o, height) - lo;
                    &temp[sy * width..(sy + 1) * width]
                };
                acc.fill(128); // rounding
                add_mulhi(acc, row(0), center);
                for (k, &kw) in side.iter().enumerate() {
                    let o = (radius - k) as isize;
                    add_mulhi_avg(acc, row(-o), row(o), kw);
                }
                for (d, &v) in drow[..width].iter_mut().zip(acc.iter()) {
                    *d = (v >> 8) as u8;
                }
            }
        },
    );

    Ok(())
}

/// `acc[i] += kw * (a[i] + b[i])` (wrapping never happens for Q8 kernels on 8-bit data).
fn add_scaled_pair(acc: &mut [u16], a: &[u16], b: &[u16], kw: u16) {
    dispatch(|| {
        for ((t, &a), &b) in acc.iter_mut().zip(a).zip(b) {
            *t += kw * (a + b);
        }
    });
}

/// `acc[i] += (t[i] * kw) >> 16`: one `pmulhuw` per vector of pixels.
fn add_mulhi(acc: &mut [u16], t: &[u16], kw: u16) {
    dispatch(|| {
        for (a, &t) in acc.iter_mut().zip(t) {
            *a += ((u32::from(t) * u32::from(kw)) >> 16) as u16;
        }
    });
}

/// `acc[i] += (avg(a[i], b[i]) * kw) >> 16` with the rounded average `pavgw` computes.
fn add_mulhi_avg(acc: &mut [u16], a: &[u16], b: &[u16], kw: u16) {
    dispatch(|| {
        for ((acc, &a), &b) in acc.iter_mut().zip(a).zip(b) {
            let avg = (u32::from(a) + u32::from(b) + 1) >> 1;
            *acc += ((avg * u32::from(kw)) >> 16) as u16;
        }
    });
}

/// Quantizes a normalized kernel to Q8 integer weights summing exactly to 256.
fn fixed_point_kernel(kernel: &[f32]) -> Vec<u16> {
    let mut q: Vec<u16> = kernel.iter().map(|&w| (w * 256.0).round() as u16).collect();
    let sum: i32 = q.iter().map(|&w| i32::from(w)).sum();
    let center = q.len() / 2;
    q[center] = (i32::from(q[center]) + 256 - sum) as u16;
    q
}

/// Allocates and returns a Gaussian-blurred copy of `src`.
pub fn gaussian_blur(src: ImageView<'_, Gray8>, sigma: f32) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    gaussian_blur_into(src, &mut dst, sigma)?;
    Ok(dst)
}

/// Applies a fast O(1)-per-pixel separable box blur with window `2 * radius + 1`.
pub fn box_blur_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    radius: usize,
) -> Result<()> {
    let width = src.width();
    let height = src.height();
    dst.resize_or_alloc(width, height)?;

    if radius == 0 {
        for y in 0..height {
            dst.row_mut(y).copy_from_slice(src.row(y));
        }
        return Ok(());
    }

    let window = (2 * radius + 1) as f32;
    let inv_w = 1.0 / window;
    let mut temp = vec![0.0_f32; width * height];

    // Horizontal sliding sum
    for y in 0..height {
        let srow = src.row(y);
        let trow = &mut temp[y * width..(y + 1) * width];
        let mut sum: f32 = 0.0;
        for k in -(radius as isize)..=(radius as isize) {
            sum += f32::from(srow[clamp_index(k, width)]);
        }
        trow[0] = sum * inv_w;
        for (x, out) in trow.iter_mut().enumerate().take(width).skip(1) {
            let add_idx = clamp_index(x as isize + radius as isize, width);
            let sub_idx = clamp_index(x as isize - radius as isize - 1, width);
            sum += f32::from(srow[add_idx]) - f32::from(srow[sub_idx]);
            *out = sum * inv_w;
        }
    }

    // Vertical sliding sum, row-wise so memory access stays sequential.
    let mut sum = vec![0.0_f32; width];
    for k in -(radius as isize)..=(radius as isize) {
        let sy = clamp_index(k, height);
        for (s, &t) in sum.iter_mut().zip(&temp[sy * width..(sy + 1) * width]) {
            *s += t;
        }
    }
    for y in 0..height {
        for (d, &s) in dst.row_mut(y).iter_mut().zip(sum.iter()) {
            *d = (s * inv_w + 0.5) as u8;
        }
        if y + 1 < height {
            let add_y = clamp_index(y as isize + radius as isize + 1, height);
            let sub_y = clamp_index(y as isize - radius as isize, height);
            let (add, sub) = (
                &temp[add_y * width..(add_y + 1) * width],
                &temp[sub_y * width..(sub_y + 1) * width],
            );
            for ((s, &a), &b) in sum.iter_mut().zip(add).zip(sub) {
                *s += a - b;
            }
        }
    }

    Ok(())
}

/// Allocates and returns a box-blurred copy of `src`.
pub fn box_blur(src: ImageView<'_, Gray8>, radius: usize) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    box_blur_into(src, &mut dst, radius)?;
    Ok(dst)
}

/// Computes 3x3 Sobel horizontal (`gx`) and vertical (`gy`) gradient images in `f32` into
/// caller-owned buffers (resized as needed). Borders are replicated.
pub fn sobel_gradients_into(
    src: ImageView<'_, Gray8>,
    gx: &mut Image<GrayF32>,
    gy: &mut Image<GrayF32>,
) -> Result<()> {
    sobel_pass(src, gx, false)?;
    sobel_pass(src, gy, true)
}

/// Allocates and computes 3x3 Sobel gradients. See [`sobel_gradients_into`].
pub fn sobel_gradients(src: ImageView<'_, Gray8>) -> Result<(Image<GrayF32>, Image<GrayF32>)> {
    let mut gx = Image::<GrayF32>::new(src.width(), src.height())?;
    let mut gy = Image::<GrayF32>::new(src.width(), src.height())?;
    sobel_gradients_into(src, &mut gx, &mut gy)?;
    Ok((gx, gy))
}

fn sobel_pass(src: ImageView<'_, Gray8>, dst: &mut Image<GrayF32>, vertical: bool) -> Result<()> {
    let width = src.width();
    let height = src.height();
    dst.resize_or_alloc(width, height)?;
    let stride = dst.stride();

    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || vec![0_i16; width],
        |tmp, y, row| {
            let (top, mid, bot) = sobel_rows(src, y);
            sobel_row(top, mid, bot, tmp, vertical);
            for (o, &v) in row[..width].iter_mut().zip(tmp.iter()) {
                *o = f32::from(v);
            }
        },
    );
    Ok(())
}

/// Source rows `y - 1`, `y`, `y + 1` with replicated borders.
pub(crate) fn sobel_rows(src: ImageView<'_, Gray8>, y: usize) -> (&[u8], &[u8], &[u8]) {
    let h = src.height();
    (
        src.row(y.saturating_sub(1)),
        src.row(y),
        src.row((y + 1).min(h - 1)),
    )
}

/// 3x3 Sobel response of one row (`d/dy` if `vertical`, else `d/dx`), replicated borders.
/// Values are in `-1020..=1020`. The interior loop is branch-free so it vectorizes.
pub(crate) fn sobel_row(top: &[u8], mid: &[u8], bot: &[u8], out: &mut [i16], vertical: bool) {
    let w = out.len();
    let at = |r: &[u8], x: usize| i16::from(r[x]);
    let edge = |x: usize| {
        let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
        if vertical {
            (at(bot, xm) + 2 * at(bot, x) + at(bot, xp))
                - (at(top, xm) + 2 * at(top, x) + at(top, xp))
        } else {
            (at(top, xp) - at(top, xm))
                + 2 * (at(mid, xp) - at(mid, xm))
                + (at(bot, xp) - at(bot, xm))
        }
    };
    if w < 3 {
        for (x, o) in out.iter_mut().enumerate() {
            *o = edge(x);
        }
        return;
    }
    let (first, last) = (edge(0), edge(w - 1));
    let n = w - 2;
    let interior = &mut out[1..=n];
    let (t0, t1, t2) = (&top[..n], &top[1..=n], &top[2..n + 2]);
    let (b0, b1, b2) = (&bot[..n], &bot[1..=n], &bot[2..n + 2]);
    if vertical {
        dispatch(|| {
            for i in 0..n {
                let b = i16::from(b0[i]) + 2 * i16::from(b1[i]) + i16::from(b2[i]);
                let t = i16::from(t0[i]) + 2 * i16::from(t1[i]) + i16::from(t2[i]);
                interior[i] = b - t;
            }
        });
    } else {
        let (m0, m2) = (&mid[..n], &mid[2..n + 2]);
        dispatch(|| {
            for i in 0..n {
                interior[i] = (i16::from(t2[i]) - i16::from(t0[i]))
                    + 2 * (i16::from(m2[i]) - i16::from(m0[i]))
                    + (i16::from(b2[i]) - i16::from(b0[i]));
            }
        });
    }
    out[0] = first;
    out[w - 1] = last;
}

#[inline]
pub(crate) fn clamp_index(idx: isize, len: usize) -> usize {
    if idx < 0 {
        0
    } else if idx as usize >= len {
        len - 1
    } else {
        idx as usize
    }
}
