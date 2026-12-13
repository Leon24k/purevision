//! FAST-9 corner detector with optional 3x3 non-maximum suppression.

use purevision_core::{Gray8, ImageView, Result, dispatch};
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

    // Bands of rows are scored and non-maximum-suppressed independently, each in a small
    // score buffer that also covers one row above and below the band.
    let t = i16::from(threshold);
    let detect_band = |y0: usize| -> Vec<KeyPoint> {
        let y1 = (y0 + BAND_ROWS).min(h - 3);
        // `scores` row `i` holds image row `y0 - 1 + i`; rows outside `3..h - 3` stay zero.
        let mut scores = vec![0_i16; (y1 - y0 + 2) * w];
        let mut scratch = Scratch::new(w - 6);
        let mut corners = Vec::new();
        for y in (y0 - 1).max(3)..(y1 + 1).min(h - 3) {
            let at = (y + 1 - y0) * w;
            let row = &mut scores[at..at + w];
            score_row(src, y, t, &mut scratch, row, |x| {
                if (y0..y1).contains(&y) {
                    corners.push((x, y));
                }
            });
        }
        corners
            .into_iter()
            .filter_map(|(x, y)| {
                let i = (y + 1 - y0) * w + x;
                let s = scores[i];
                // 3x3 non-maximum suppression (ties broken towards the top-left).
                let is_max = !nonmax_suppression
                    || (s >= scores[i - w - 1]
                        && s >= scores[i - w]
                        && s >= scores[i - w + 1]
                        && s >= scores[i - 1]
                        && s > scores[i + 1]
                        && s > scores[i + w - 1]
                        && s > scores[i + w]
                        && s > scores[i + w + 1]);
                is_max.then(|| KeyPoint::new(x as f32, y as f32, f32::from(s)))
            })
            .collect()
    };

    let starts = (3..h - 3).step_by(BAND_ROWS);
    #[cfg(feature = "parallel")]
    if w * h >= 65_536 && rayon::current_num_threads() > 1 {
        let bands: Vec<Vec<KeyPoint>> = starts
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(detect_band)
            .collect();
        return Ok(bands.into_iter().flatten().collect());
    }
    Ok(starts.flat_map(detect_band).collect())
}

/// Rows per independently processed band.
const BAND_ROWS: usize = 32;

/// Scores row `y` (`3 <= y < h - 3`) into `row` (0 = not a corner) and reports each corner's `x`.
fn score_row(
    src: ImageView<'_, Gray8>,
    y: usize,
    t: i16,
    scratch: &mut Scratch,
    row: &mut [i16],
    mut found: impl FnMut(usize),
) {
    // The seven source rows the circle touches, `rows[3]` being the center row.
    let rows: [&[u8]; 7] = std::array::from_fn(|i| src.row(y + i - 3));
    let n = scratch.flags.len();
    // Rejection test, vectorized over the row: a contiguous arc of 9 pixels on the 16-pixel
    // circle contains at least one pixel of each of the 8 opposite pairs.
    let center = &rows[3][3..3 + n];
    let ring_rows: [&[u8]; 16] = std::array::from_fn(|k| {
        let (dx, dy) = CIRCLE[k];
        &rows[(3 + dy) as usize][(3 + dx) as usize..][..n]
    });
    pair_test(scratch, center, &ring_rows, t as u8);

    for (i, _) in scratch.flags.iter().enumerate().filter(|&(_, &f)| f != 0) {
        let x = i + 3;
        let p = i16::from(rows[3][x]);
        let (hi, lo) = (p + t, p - t);
        let mut ring = [0_i16; 16];
        let (mut bright, mut dark) = (0_u32, 0_u32);
        for (k, (r, &(dx, dy))) in ring.iter_mut().zip(CIRCLE.iter()).enumerate() {
            *r = i16::from(rows[(3 + dy) as usize][(x as isize + dx) as usize]);
            bright |= u32::from(*r > hi) << k;
            dark |= u32::from(*r < lo) << k;
        }
        if has_arc_of_9(bright) || has_arc_of_9(dark) {
            let score = fast_score(p, &ring);
            row[x] = score;
            if score > 0 {
                found(x);
            }
        }
    }
}

/// Per-band row buffers for the vectorized rejection test.
struct Scratch {
    flags: Vec<u8>,
    hi: Vec<u8>,
    lo: Vec<u8>,
    bright: Vec<u8>,
    dark: Vec<u8>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        let row = || vec![0_u8; n];
        Self {
            flags: row(),
            hi: row(),
            lo: row(),
            bright: row(),
            dark: row(),
        }
    }
}

/// Sets `flags[i] != 0` where, for every opposite pair of circle pixels, at least one is
/// brighter than `center + t`, or for every pair at least one is darker than `center - t`.
fn pair_test(s: &mut Scratch, center: &[u8], ring: &[&[u8]; 16], t: u8) {
    for ((hi, lo), &c) in s.hi.iter_mut().zip(s.lo.iter_mut()).zip(center) {
        *hi = c.saturating_add(t);
        *lo = c.saturating_sub(t);
    }
    s.bright.fill(0xFF);
    s.dark.fill(0xFF);
    for k in 0..8 {
        pair_step::<false>(&mut s.bright, ring[k], ring[k + 8], &s.hi);
        pair_step::<true>(&mut s.dark, ring[k], ring[k + 8], &s.lo);
    }
    for ((f, &b), &d) in s.flags.iter_mut().zip(&s.bright).zip(&s.dark) {
        *f = b | d;
    }
}

/// `acc[i] &= 0xFF` if either pixel of the pair passes the test against `bound`, else `0`.
/// `BELOW` selects the dark test (`pixel < bound`) instead of the bright one.
fn pair_step<const BELOW: bool>(acc: &mut [u8], a: &[u8], b: &[u8], bound: &[u8]) {
    dispatch(|| {
        for ((acc, (&a, &b)), &bound) in acc.iter_mut().zip(a.iter().zip(b)).zip(bound) {
            let hit = if BELOW {
                a.min(b) < bound
            } else {
                a.max(b) > bound
            };
            *acc &= 0_u8.wrapping_sub(u8::from(hit));
        }
    });
}

/// `true` when the 16-bit circular mask has 9 or more consecutive set bits.
#[inline]
fn has_arc_of_9(mask: u32) -> bool {
    let m = mask | (mask << 16); // unroll the circle so wrapped runs are contiguous
    let run2 = m & (m >> 1);
    let run4 = run2 & (run2 >> 2);
    let run8 = run4 & (run4 >> 4);
    run8 & (m >> 8) != 0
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
