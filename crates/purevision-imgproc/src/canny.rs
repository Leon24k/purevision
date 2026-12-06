//! Canny edge detector (Sobel gradients, non-maximum suppression, double threshold & hysteresis).

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::filter::{sobel_row, sobel_rows};
use crate::rows::for_each_row;

/// Runs Canny edge detection on a (typically pre-smoothed) grayscale view and writes edges (`0` or `255`) into `dst`.
pub fn canny_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    low_threshold: f32,
    high_threshold: f32,
) -> Result<()> {
    // tan(22.5 deg) in Q15 for the integer direction test (as in OpenCV).
    const TG22: i32 = 13_573;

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

    // Squared L2 magnitude (exact in i32 and in f32: at most 2 * 1020^2 < 2^24), so no sqrt.
    let (low2, high2) = (
        low_threshold * low_threshold,
        high_threshold * high_threshold,
    );
    let grads = |y: usize, gx: &mut [i16], gy: &mut [i16]| {
        let (top, mid, bot) = sobel_rows(src, y);
        sobel_row(top, mid, bot, gx, false);
        sobel_row(top, mid, bot, gy, true);
    };
    let mut mag = vec![0_i32; width * height];
    for_each_row(
        &mut mag,
        width,
        height,
        || (vec![0_i16; width], vec![0_i16; width]),
        |(gx, gy), y, row| {
            grads(y, gx, gy);
            for ((m, &dx), &dy) in row.iter_mut().zip(gx.iter()).zip(gy.iter()) {
                let (dx, dy) = (i32::from(dx), i32::from(dy));
                *m = dx * dx + dy * dy;
            }
        },
    );

    // Non-maximum suppression + double threshold classification, row-parallel. Gradients of the
    // center row are recomputed (cheap) instead of being stored. 0 = none, 1 = weak, 2 = strong.
    let mut state = vec![0_u8; width * height];
    for_each_row(
        &mut state,
        width,
        height,
        || (vec![0_i16; width], vec![0_i16; width]),
        |(gx, gy), y, srow| {
            if y == 0 || y == height - 1 {
                return;
            }
            grads(y, gx, gy);
            let (up, row, down) = (
                &mag[(y - 1) * width..y * width],
                &mag[y * width..(y + 1) * width],
                &mag[(y + 1) * width..(y + 2) * width],
            );
            for x in 1..(width - 1) {
                let m = row[x];
                if (m as f32) < low2 {
                    continue;
                }
                let (dx, dy) = (i32::from(gx[x]), i32::from(gy[x]));
                let (adx, ady) = (dx.abs(), dy.abs());
                let tg22x = adx * TG22;
                let ys = ady << 15;
                // Strict on one side so plateaus yield one-pixel-wide edges (OpenCV semantics).
                let is_max = if ys < tg22x {
                    m > row[x - 1] && m >= row[x + 1] // 0 deg
                } else if ys > tg22x + (adx << 16) {
                    m > up[x] && m >= down[x] // 90 deg
                } else if (dx ^ dy) >= 0 {
                    m > up[x - 1] && m > down[x + 1] // 45 deg
                } else {
                    m > up[x + 1] && m > down[x - 1] // 135 deg
                };
                if is_max {
                    srow[x] = if m as f32 >= high2 { 2 } else { 1 };
                }
            }
        },
    );

    hysteresis(&mut state, width, height);
    for y in 0..height {
        let srow = &state[y * width..(y + 1) * width];
        for (d, &s) in dst.row_mut(y).iter_mut().zip(srow) {
            *d = if s == 2 { 255 } else { 0 };
        }
    }
    Ok(())
}

/// Promotes weak pixels (1) 8-connected to strong ones (2) to strong.
fn hysteresis(state: &mut [u8], width: usize, height: usize) {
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
