//! Canny edge detector (Sobel gradients, non-maximum suppression, double threshold & hysteresis).

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::filter::sobel_gradients;
use crate::rows::for_each_row;
use crate::simd::gradient_magnitude_row_f32;

/// Runs Canny edge detection on a (typically pre-smoothed) grayscale view and writes edges (`0` or `255`) into `dst`.
pub fn canny_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    low_threshold: f32,
    high_threshold: f32,
) -> Result<()> {
    // Tangent boundaries for 22.5 deg and 67.5 deg
    const TAN_22_5: f32 = 0.414_213_57;
    const TAN_67_5: f32 = 2.414_213_6;

    if low_threshold < 0.0 || high_threshold <= low_threshold {
        return Err(VisionError::InvalidParameter {
            name: "low_threshold/high_threshold",
            reason: "require 0.0 <= low_threshold < high_threshold",
        });
    }

    let width = src.width();
    let height = src.height();
    dst.resize_or_alloc(width, height)?;

    if width < 3 || height < 3 {
        dst.fill(&[0]);
        return Ok(());
    }

    let (gx, gy) = sobel_gradients(src)?;

    let mut mag = vec![0.0_f32; width * height];
    for_each_row(
        &mut mag,
        width,
        height,
        || (),
        |(), y, row| {
            gradient_magnitude_row_f32(gx.row(y), gy.row(y), row);
        },
    );

    // Non-maximum suppression + double threshold classification, row-parallel:
    // 0 = none, 1 = weak, 2 = strong
    let mut state = vec![0_u8; width * height];
    for_each_row(
        &mut state,
        width,
        height,
        || (),
        |(), y, srow| {
            if y == 0 || y == height - 1 {
                return;
            }
            let at = |xx: usize, yy: usize| mag[yy * width + xx];
            let (gx_row, gy_row) = (gx.row(y), gy.row(y));
            for x in 1..(width - 1) {
                let m = at(x, y);
                if m < low_threshold {
                    continue;
                }
                let (dx, dy) = (gx_row[x], gy_row[x]);
                let (adx, ady) = (dx.abs(), dy.abs());
                let (n1, n2) = if ady <= adx * TAN_22_5 {
                    (at(x - 1, y), at(x + 1, y)) // 0 deg
                } else if ady >= adx * TAN_67_5 {
                    (at(x, y - 1), at(x, y + 1)) // 90 deg
                } else if (dx >= 0.0) == (dy >= 0.0) {
                    (at(x - 1, y - 1), at(x + 1, y + 1)) // 45 deg
                } else {
                    (at(x + 1, y - 1), at(x - 1, y + 1)) // 135 deg
                };
                if m >= n1 && m >= n2 {
                    srow[x] = if m >= high_threshold { 2 } else { 1 };
                }
            }
        },
    );

    // Hysteresis edge tracking (8-connected flood fill from strong edges)
    let mut stack: Vec<usize> = state
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| (s == 2).then_some(i))
        .collect();
    while let Some(idx) = stack.pop() {
        let (x, y) = (idx % width, idx / width);
        for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
            for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                let n = ny * width + nx;
                if state[n] == 1 {
                    state[n] = 2;
                    stack.push(n);
                }
            }
        }
    }

    for y in 0..height {
        let srow = &state[y * width..(y + 1) * width];
        for (d, &s) in dst.row_mut(y).iter_mut().zip(srow) {
            *d = if s == 2 { 255 } else { 0 };
        }
    }

    Ok(())
}

/// Allocates and runs Canny edge detection on `src`.
pub fn canny(
    src: ImageView<'_, Gray8>,
    low_threshold: f32,
    high_threshold: f32,
) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    canny_into(src, &mut dst, low_threshold, high_threshold)?;
    Ok(dst)
}
