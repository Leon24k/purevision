//! FAST-9 corner detector with optional 3x3 non-maximum suppression.

use purevision_core::{Gray8, ImageView, Result};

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

    let t = i16::from(threshold);
    let mut scores = if nonmax_suppression {
        vec![0_i16; w * h]
    } else {
        Vec::new()
    };
    let mut raw_points = Vec::new();

    for y in 3..(h - 3) {
        let center_row = src.row(y);
        for x in 3..(w - 3) {
            let p = i16::from(center_row[x]);
            let hi = p + t;
            let lo = p - t;

            // High-speed compass rejection on indices 0 (N), 4 (E), 8 (S), 12 (W).
            // Any contiguous arc of 9 pixels on a 16-pixel circle must include at least 2 cardinals.
            let p0 = i16::from(src.row(y - 3)[x]);
            let p8 = i16::from(src.row(y + 3)[x]);
            let p4 = i16::from(center_row[x + 3]);
            let p12 = i16::from(center_row[x - 3]);

            let bright_cardinals = usize::from(p0 > hi)
                + usize::from(p4 > hi)
                + usize::from(p8 > hi)
                + usize::from(p12 > hi);
            let dark_cardinals = usize::from(p0 < lo)
                + usize::from(p4 < lo)
                + usize::from(p8 < lo)
                + usize::from(p12 < lo);

            if bright_cardinals < 2 && dark_cardinals < 2 {
                continue;
            }

            // Sample all 16 circle pixels
            let mut ring = [0_i16; 16];
            for (i, &(dx, dy)) in CIRCLE.iter().enumerate() {
                let sy = (y as isize + dy) as usize;
                let sx = (x as isize + dx) as usize;
                ring[i] = i16::from(src.row(sy)[sx]);
            }

            if !has_contiguous_arc(&ring, hi, lo) {
                continue;
            }

            let score = fast_score(p, &ring);
            if nonmax_suppression {
                scores[y * w + x] = score;
            } else {
                raw_points.push(KeyPoint::new(x as f32, y as f32, f32::from(score)));
            }
        }
    }

    if !nonmax_suppression {
        return Ok(raw_points);
    }

    // 3x3 Non-maximum suppression
    let mut keypoints = Vec::new();
    for y in 3..(h - 3) {
        for x in 3..(w - 3) {
            let s = scores[y * w + x];
            if s <= 0 {
                continue;
            }
            let is_max = s >= scores[(y - 1) * w + (x - 1)]
                && s >= scores[(y - 1) * w + x]
                && s >= scores[(y - 1) * w + (x + 1)]
                && s >= scores[y * w + (x - 1)]
                && s > scores[y * w + (x + 1)]
                && s > scores[(y + 1) * w + (x - 1)]
                && s > scores[(y + 1) * w + x]
                && s > scores[(y + 1) * w + (x + 1)];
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
