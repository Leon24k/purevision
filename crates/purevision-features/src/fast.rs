//! FAST-9 corner detector with optional 3x3 non-maximum suppression.

use purevision_core::{Gray8, ImageView, Result};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::KeyPoint;

/// 16-pixel Bresenham circle of radius 3 around `(0, 0)`.
const CIRCLE: [(isize, isize); 16] = [
    (0, -3),
    (1, -3),
    (2, -2),
    (3, -1),
    (3, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 3),
    (-1, 3),
    (-2, 2),
    (-3, 1),
    (-3, 0),
    (-3, -1),
    (-2, -2),
    (-1, -3),
];

/// Detects FAST-9 corners on a grayscale image.
///
/// A pixel is considered a corner if at least 9 contiguous pixels on the 16-pixel circle
/// are all strictly brighter than `center + threshold` or all strictly darker than `center - threshold`.
pub fn detect_fast(
    src: ImageView<'_, Gray8>,
    threshold: u8,
    nonmax_suppression: bool,
) -> Result<Vec<KeyPoint>> {
    let w = src.width();
    let h = src.height();
    if w < 7 || h < 7 {
        return Ok(Vec::new());
    }

    // Corner score per pixel (0 = not a corner), rows scored in parallel.
    let t = i16::from(threshold);
    let mut scores = vec![0_i16; w * h];
    let score_row = |(y, row): (usize, &mut [i16])| {
        if y < 3 || y >= h - 3 {
            return;
        }
        let center_row = src.row(y);
        let (north, south) = (src.row(y - 3), src.row(y + 3));
        for x in 3..(w - 3) {
            let p = i16::from(center_row[x]);
            let (hi, lo) = (p + t, p - t);

            // High-speed compass rejection on indices 0 (N), 4 (E), 8 (S), 12 (W).
            // Any contiguous arc of 9 pixels on a 16-pixel circle must include at least 2 cardinals.
            let cardinals = [north[x], center_row[x + 3], south[x], center_row[x - 3]];
            let bright = cardinals.iter().filter(|&&v| i16::from(v) > hi).count();
            let dark = cardinals.iter().filter(|&&v| i16::from(v) < lo).count();
            if bright < 2 && dark < 2 {
                continue;
            }

            let mut ring = [0_i16; 16];
            for (r, &(dx, dy)) in ring.iter_mut().zip(CIRCLE.iter()) {
                *r = i16::from(src.row((y as isize + dy) as usize)[(x as isize + dx) as usize]);
            }
            if has_contiguous_arc(&ring, hi, lo) {
                row[x] = fast_score(p, &ring);
            }
        }
    };
    #[cfg(feature = "parallel")]
    {
        // Bands of rows: one Rayon task per row costs more than scoring the row.
        let band = h.div_ceil(rayon::current_num_threads() * 4).max(1);
        scores
            .par_chunks_mut(w * band)
            .enumerate()
            .for_each(|(b, rows)| {
                for (i, row) in rows.chunks_mut(w).enumerate() {
                    score_row((b * band + i, row));
                }
            });
    }
    #[cfg(not(feature = "parallel"))]
    scores.chunks_mut(w).enumerate().for_each(score_row);

    let mut keypoints = Vec::new();
    for y in 3..(h - 3) {
        for x in 3..(w - 3) {
            let s = scores[y * w + x];
            if s <= 0 {
                continue;
            }
            // 3x3 non-maximum suppression (ties broken towards the top-left).
            let is_max = !nonmax_suppression
                || (s >= scores[(y - 1) * w + (x - 1)]
                    && s >= scores[(y - 1) * w + x]
                    && s >= scores[(y - 1) * w + (x + 1)]
                    && s >= scores[y * w + (x - 1)]
                    && s > scores[y * w + (x + 1)]
                    && s > scores[(y + 1) * w + (x - 1)]
                    && s > scores[(y + 1) * w + x]
                    && s > scores[(y + 1) * w + (x + 1)]);
            if is_max {
                keypoints.push(KeyPoint::new(x as f32, y as f32, f32::from(s)));
            }
        }
    }

    Ok(keypoints)
}

#[inline]
fn has_contiguous_arc(ring: &[i16; 16], hi: i16, lo: i16) -> bool {
    let mut bright_run = 0_usize;
    let mut dark_run = 0_usize;

    // Traverse up to 16 + 8 elements to catch wrap-around arcs of length 9
    for i in 0..24 {
        let v = ring[i & 15];
        if v > hi {
            bright_run += 1;
            dark_run = 0;
            if bright_run >= 9 {
                return true;
            }
        } else if v < lo {
            dark_run += 1;
            bright_run = 0;
            if dark_run >= 9 {
                return true;
            }
        } else {
            bright_run = 0;
            dark_run = 0;
        }
    }
    false
}

/// Computes FAST corner strength (sum of absolute differences above/below center).
#[inline]
fn fast_score(center: i16, ring: &[i16; 16]) -> i16 {
    let mut bright_sum = 0_i32;
    let mut dark_sum = 0_i32;
    for &v in ring {
        let d = i32::from(v - center);
        if d > 0 {
            bright_sum += d;
        } else {
            dark_sum -= d;
        }
    }
    bright_sum.max(dark_sum).min(i32::from(i16::MAX)) as i16
}
