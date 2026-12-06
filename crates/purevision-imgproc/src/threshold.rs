//! Fixed and Otsu automatic thresholding operators.

use purevision_core::{Gray8, Image, ImageView, Result};

/// Thresholding mode applied per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThresholdMode {
    /// `if px > thresh { max_val } else { 0 }`
    Binary,
    /// `if px > thresh { 0 } else { max_val }`
    BinaryInv,
    /// `if px > thresh { thresh } else { px }`
    Trunc,
    /// `if px > thresh { px } else { 0 }`
    ToZero,
    /// `if px > thresh { 0 } else { px }`
    ToZeroInv,
}

/// Applies thresholding to `src` and writes the output into `dst`.
pub fn threshold_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    thresh: u8,
    max_val: u8,
    mode: ThresholdMode,
) -> Result<()> {
    let width = src.width();
    let height = src.height();
    dst.resize_or_alloc(width, height)?;

    for y in 0..height {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        match mode {
            ThresholdMode::Binary => {
                for (&s, d) in srow.iter().zip(drow.iter_mut()) {
                    *d = if s > thresh { max_val } else { 0 };
                }
            }
            ThresholdMode::BinaryInv => {
                for (&s, d) in srow.iter().zip(drow.iter_mut()) {
                    *d = if s > thresh { 0 } else { max_val };
                }
            }
            ThresholdMode::Trunc => {
                for (&s, d) in srow.iter().zip(drow.iter_mut()) {
                    *d = s.min(thresh);
                }
            }
            ThresholdMode::ToZero => {
                for (&s, d) in srow.iter().zip(drow.iter_mut()) {
                    *d = if s > thresh { s } else { 0 };
                }
            }
            ThresholdMode::ToZeroInv => {
                for (&s, d) in srow.iter().zip(drow.iter_mut()) {
                    *d = if s > thresh { 0 } else { s };
                }
            }
        }
    }
    Ok(())
}

/// Allocates and applies thresholding to `src`.
pub fn threshold(
    src: ImageView<'_, Gray8>,
    thresh: u8,
    max_val: u8,
    mode: ThresholdMode,
) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    threshold_into(src, &mut dst, thresh, max_val, mode)?;
    Ok(dst)
}

/// Computes the optimal global binary threshold using Otsu's inter-class variance method.
pub fn otsu_threshold_value(src: ImageView<'_, Gray8>) -> u8 {
    let mut hist = [0_u64; 256];
    let total = (src.width() * src.height()) as f64;

    for row in src.rows() {
        for &p in row {
            hist[usize::from(p)] += 1;
        }
    }

    let mut sum_all = 0.0_f64;
    for (i, &count) in hist.iter().enumerate() {
        sum_all += (i as f64) * (count as f64);
    }

    let mut sum_bg = 0.0_f64;
    let mut weight_bg = 0.0_f64;
    let mut max_var = -1.0_f64;
    let mut best_t = 0_u8;

    for (t, &count) in hist.iter().enumerate() {
        weight_bg += count as f64;
        if weight_bg <= 0.0 {
            continue;
        }
        let weight_fg = total - weight_bg;
        if weight_fg <= 0.0 {
            break;
        }
        sum_bg += (t as f64) * (count as f64);

        let mean_bg = sum_bg / weight_bg;
        let mean_fg = (sum_all - sum_bg) / weight_fg;
        let diff = mean_bg - mean_fg;
        let between_var = weight_bg * weight_fg * diff * diff;

        if between_var > max_var {
            max_var = between_var;
            best_t = t as u8;
        }
    }

    best_t
}

/// Computes Otsu's threshold and applies binary thresholding into `dst`, returning the chosen threshold value.
pub fn otsu_threshold_into(src: ImageView<'_, Gray8>, dst: &mut Image<Gray8>) -> Result<u8> {
    let t = otsu_threshold_value(src);
    threshold_into(src, dst, t, 255, ThresholdMode::Binary)?;
    Ok(t)
}

/// Allocates and binarizes `src` with Otsu's threshold; returns the mask and the threshold.
pub fn otsu_threshold(src: ImageView<'_, Gray8>) -> Result<(Image<Gray8>, u8)> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    let t = otsu_threshold_into(src, &mut dst)?;
    Ok((dst, t))
}
