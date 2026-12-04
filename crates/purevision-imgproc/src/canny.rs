//! Canny edge detector (Sobel gradients, non-maximum suppression, double threshold & hysteresis).

use std::collections::VecDeque;

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::filter::sobel_gradients;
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

    // Compute gradient magnitude per row using SIMD
    let mut mag = vec![0.0_f32; width * height];
    for y in 0..height {
        gradient_magnitude_row_f32(gx.row(y), gy.row(y), &mut mag[y * width..(y + 1) * width]);
    }

    // Non-maximum suppression + double threshold classification:
    // 0 = none, 1 = weak, 2 = strong
    let mut state = vec![0_u8; width * height];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    for y in 1..(height - 1) {
        let gx_row = gx.row(y);
        let gy_row = gy.row(y);
        for x in 1..(width - 1) {
            let m = mag[y * width + x];
            if m < low_threshold {
                continue;
            }

            let dx = gx_row[x];
            let dy = gy_row[x];
            let adx = dx.abs();
            let ady = dy.abs();

            let (n1, n2) = if ady <= adx * TAN_22_5 {
                // 0 deg (horizontal gradient -> compare left/right)
                (mag[y * width + (x - 1)], mag[y * width + (x + 1)])
            } else if ady >= adx * TAN_67_5 {
                // 90 deg (vertical gradient -> compare top/bottom)
                (mag[(y - 1) * width + x], mag[(y + 1) * width + x])
            } else if (dx >= 0.0) == (dy >= 0.0) {
                // 45 deg diagonal
                (
                    mag[(y - 1) * width + (x - 1)],
                    mag[(y + 1) * width + (x + 1)],
                )
            } else {
                // 135 deg diagonal
                (
                    mag[(y - 1) * width + (x + 1)],
                    mag[(y + 1) * width + (x - 1)],
                )
            };

            if m >= n1 && m >= n2 {
                if m >= high_threshold {
                    state[y * width + x] = 2;
                    queue.push_back((x, y));
                } else {
                    state[y * width + x] = 1;
                }
            }
        }
    }

    // Hysteresis edge tracking (8-connected BFS from strong edges)
    while let Some((x, y)) = queue.pop_front() {
        let y_start = y.saturating_sub(1);
        let y_end = (y + 1).min(height - 1);
        let x_start = x.saturating_sub(1);
        let x_end = (x + 1).min(width - 1);

        for ny in y_start..=y_end {
            for nx in x_start..=x_end {
                let idx = ny * width + nx;
                if state[idx] == 1 {
                    state[idx] = 2;
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    for y in 0..height {
        let drow = dst.row_mut(y);
        let srow = &state[y * width..(y + 1) * width];
        for (d, &s) in drow.iter_mut().zip(srow.iter()) {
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
