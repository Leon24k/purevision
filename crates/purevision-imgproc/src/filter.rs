//! Separable Gaussian blur, fast box blur, and Sobel gradient operators.

use purevision_core::{Gray8, GrayF32, Image, ImageView, Result, VisionError};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::simd::{PARALLEL_PIXEL_THRESHOLD, weighted_add_row_f32};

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
/// Uses `pulp` runtime-dispatched SIMD FMA accumulation on vertical passes and optional `rayon` row parallelism.
pub fn gaussian_blur_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    sigma: f32,
) -> Result<()> {
    let kernel = gaussian_kernel_1d(sigma)?;
    let radius = kernel.len() / 2;
    let width = src.width();
    let height = src.height();
    dst.resize_or_alloc(width, height)?;

    // Pass 1: Horizontal convolution (u8 -> f32 temp buffer)
    let mut temp = vec![0.0_f32; width * height];
    let use_parallel = width * height >= PARALLEL_PIXEL_THRESHOLD;

    let horiz_row = |y: usize, trow: &mut [f32]| {
        let srow = src.row(y);
        for (x, out) in trow.iter_mut().enumerate().take(width) {
            let mut acc = 0.0_f32;
            for (k_idx, &kw) in kernel.iter().enumerate() {
                let sx = clamp_index(x as isize + k_idx as isize - radius as isize, width);
                acc += f32::from(srow[sx]) * kw;
            }
            *out = acc;
        }
    };

    #[cfg(feature = "parallel")]
    if use_parallel {
        temp.par_chunks_exact_mut(width)
            .enumerate()
            .for_each(|(y, trow)| horiz_row(y, trow));
    } else {
        for (y, trow) in temp.chunks_exact_mut(width).enumerate() {
            horiz_row(y, trow);
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = use_parallel;
        for (y, trow) in temp.chunks_exact_mut(width).enumerate() {
            horiz_row(y, trow);
        }
    }

    // Pass 2: Vertical convolution using SIMD FMA row accumulation (`weighted_add_row_f32`)
    let dst_stride = dst.stride();
    let dst_raw = dst.as_raw_slice_mut();

    let vert_row = |y: usize, drow_full: &mut [u8]| {
        let mut acc = vec![0.0_f32; width];
        for (k_idx, &kw) in kernel.iter().enumerate() {
            let sy = clamp_index(y as isize + k_idx as isize - radius as isize, height);
            let trow = &temp[sy * width..(sy + 1) * width];
            weighted_add_row_f32(&mut acc, trow, kw);
        }
        let drow = &mut drow_full[..width];
        for (d, &v) in drow.iter_mut().zip(acc.iter()) {
            *d = v.round().clamp(0.0, 255.0) as u8;
        }
    };

    #[cfg(feature = "parallel")]
    if use_parallel {
        dst_raw
            .par_chunks_exact_mut(dst_stride)
            .take(height)
            .enumerate()
            .for_each(|(y, drow)| vert_row(y, drow));
    } else {
        for (y, drow) in dst_raw
            .chunks_exact_mut(dst_stride)
            .take(height)
            .enumerate()
        {
            vert_row(y, drow);
        }
    }

    #[cfg(not(feature = "parallel"))]
    for (y, drow) in dst_raw
        .chunks_exact_mut(dst_stride)
        .take(height)
        .enumerate()
    {
        vert_row(y, drow);
    }

    Ok(())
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

    // Vertical sliding sum
    for x in 0..width {
        let mut sum: f32 = 0.0;
        for k in -(radius as isize)..=(radius as isize) {
            let sy = clamp_index(k, height);
            sum += temp[sy * width + x];
        }
        dst.row_mut(0)[x] = (sum * inv_w).round().clamp(0.0, 255.0) as u8;
        for y in 1..height {
            let add_y = clamp_index(y as isize + radius as isize, height);
            let sub_y = clamp_index(y as isize - radius as isize - 1, height);
            sum += temp[add_y * width + x] - temp[sub_y * width + x];
            dst.row_mut(y)[x] = (sum * inv_w).round().clamp(0.0, 255.0) as u8;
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

/// Computes 3x3 Sobel horizontal (`gx`) and vertical (`gy`) gradient images in `f32`.
pub fn sobel_gradients(src: ImageView<'_, Gray8>) -> Result<(Image<GrayF32>, Image<GrayF32>)> {
    let width = src.width();
    let height = src.height();
    let mut gx = Image::<GrayF32>::new(width, height)?;
    let mut gy = Image::<GrayF32>::new(width, height)?;

    for y in 0..height {
        let ym1 = clamp_index(y as isize - 1, height);
        let yp1 = clamp_index(y as isize + 1, height);
        let r_top = src.row(ym1);
        let r_mid = src.row(y);
        let r_bot = src.row(yp1);

        let gx_row = gx.row_mut(y);
        let gy_row = gy.row_mut(y);

        for x in 0..width {
            let xm1 = clamp_index(x as isize - 1, width);
            let xp1 = clamp_index(x as isize + 1, width);

            let tl = f32::from(r_top[xm1]);
            let tc = f32::from(r_top[x]);
            let tr = f32::from(r_top[xp1]);
            let ml = f32::from(r_mid[xm1]);
            let mr = f32::from(r_mid[xp1]);
            let bl = f32::from(r_bot[xm1]);
            let bc = f32::from(r_bot[x]);
            let br = f32::from(r_bot[xp1]);

            gx_row[x] = (-tl + tr) + 2.0 * (-ml + mr) + (-bl + br);
            gy_row[x] = (-tl - 2.0 * tc - tr) + (bl + 2.0 * bc + br);
        }
    }

    Ok((gx, gy))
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
