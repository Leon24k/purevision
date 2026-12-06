//! Robust homography estimation: normalized DLT + RANSAC + least-squares refit on inliers.

use purevision_core::{Homography, Point2f, Result, VisionError};

/// RANSAC configuration for [`find_homography`].
#[derive(Debug, Clone, Copy)]
pub struct RansacParams {
    /// Maximum reprojection error (pixels, in the destination image) for a match to be an inlier.
    pub reproj_threshold: f32,
    /// Upper bound on RANSAC iterations (the adaptive count is usually far lower).
    pub max_iters: usize,
    /// Desired probability of drawing at least one all-inlier sample (`0 < confidence < 1`).
    pub confidence: f64,
    /// Seed of the internal PRNG, results are deterministic for a given seed.
    pub seed: u64,
}

impl Default for RansacParams {
    fn default() -> Self {
        Self {
            reproj_threshold: 3.0,
            max_iters: 2000,
            confidence: 0.995,
            seed: 0x5EED,
        }
    }
}

/// Result of [`find_homography`].
#[derive(Debug, Clone, PartialEq)]
pub struct HomographyEstimate {
    /// Transform mapping `src` points onto `dst` points.
    pub homography: Homography,
    /// `inliers[i]` is `true` when correspondence `i` agrees with `homography`.
    pub inliers: Vec<bool>,
    /// Number of `true` entries in `inliers`.
    pub inlier_count: usize,
}

/// Estimates the homography mapping `src[i]` to `dst[i]`, robust to outliers.
///
/// Returns `Ok(None)` when no model with at least 4 inliers exists (too few or degenerate points).
///
/// ```
/// use purevision_core::{Homography, Point2f};
/// use purevision_features::{RansacParams, find_homography};
///
/// let truth = Homography::from_rows([[1.1, 0.1, 5.0], [-0.05, 0.9, 3.0], [1e-4, 2e-4, 1.0]]);
/// let src: Vec<Point2f> = (0..20)
///     .map(|i| Point2f::new((i % 5) as f32 * 30.0, (i / 5) as f32 * 25.0))
///     .collect();
/// let mut dst: Vec<Point2f> = src.iter().map(|&p| truth.apply(p).unwrap()).collect();
/// dst[3] = Point2f::new(500.0, -40.0); // outlier
///
/// let est = find_homography(&src, &dst, RansacParams::default())?.expect("model");
/// assert_eq!(est.inlier_count, 19);
/// assert!(!est.inliers[3]);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn find_homography(
    src: &[Point2f],
    dst: &[Point2f],
    params: RansacParams,
) -> Result<Option<HomographyEstimate>> {
    if src.len() != dst.len() {
        return Err(VisionError::InvalidParameter {
            name: "src/dst",
            reason: "must have the same length",
        });
    }
    if !(params.reproj_threshold > 0.0 && params.confidence > 0.0 && params.confidence < 1.0) {
        return Err(VisionError::InvalidParameter {
            name: "params",
            reason: "require reproj_threshold > 0 and 0 < confidence < 1",
        });
    }
    let n = src.len();
    if n < 4 {
        return Ok(None);
    }

    let thresh_sq = f64::from(params.reproj_threshold).powi(2);
    let mut rng = params.seed | 1;
    let mut best: Option<(Homography, usize)> = None;
    let mut needed_iters = params.max_iters;
    let mut iter = 0;

    while iter < needed_iters.min(params.max_iters) {
        iter += 1;
        let sample = sample_4(&mut rng, n);
        let (s4, d4) = (sample.map(|i| src[i]), sample.map(|i| dst[i]));
        if is_degenerate(&s4) || is_degenerate(&d4) {
            continue;
        }
        let Some(h) = fit_dlt(&s4, &d4) else {
            continue;
        };
        let count = count_inliers(&h, src, dst, thresh_sq);
        if best.as_ref().is_none_or(|(_, c)| count > *c) {
            best = Some((h, count));
            // Adaptive stopping: iterations needed to hit an all-inlier sample with `confidence`.
            let w = count as f64 / n as f64;
            let denom = (1.0 - w.powi(4)).max(f64::MIN_POSITIVE).ln();
            if denom < 0.0 {
                needed_iters = ((1.0 - params.confidence).ln() / denom).ceil() as usize;
            }
        }
    }

    let Some((mut h, _)) = best else {
        return Ok(None);
    };
    // Refit on all inliers (twice: the refined model can admit a few more inliers).
    for _ in 0..2 {
        let inl = inlier_mask(&h, src, dst, thresh_sq);
        let (s, d): (Vec<_>, Vec<_>) = (0..n).filter(|&i| inl[i]).map(|i| (src[i], dst[i])).unzip();
        if s.len() < 4 {
            break;
        }
        match fit_dlt(&s, &d) {
            Some(refined) => h = refined,
            None => break,
        }
    }

    let inliers = inlier_mask(&h, src, dst, thresh_sq);
    let inlier_count = inliers.iter().filter(|&&v| v).count();
    if inlier_count < 4 {
        return Ok(None);
    }
    Ok(Some(HomographyEstimate {
        homography: h.normalized(),
        inliers,
        inlier_count,
    }))
}

fn reproj_err_sq(h: &Homography, s: Point2f, d: Point2f) -> f64 {
    h.apply(s).map_or(f64::INFINITY, |p| {
        f64::from(p.x - d.x).powi(2) + f64::from(p.y - d.y).powi(2)
    })
}

fn inlier_mask(h: &Homography, src: &[Point2f], dst: &[Point2f], thresh_sq: f64) -> Vec<bool> {
    src.iter()
        .zip(dst)
        .map(|(&s, &d)| reproj_err_sq(h, s, d) <= thresh_sq)
        .collect()
}

fn count_inliers(h: &Homography, src: &[Point2f], dst: &[Point2f], thresh_sq: f64) -> usize {
    src.iter()
        .zip(dst)
        .filter(|&(&s, &d)| reproj_err_sq(h, s, d) <= thresh_sq)
        .count()
}

/// Draws 4 distinct indices in `0..n` (xorshift64*).
fn sample_4(state: &mut u64, n: usize) -> [usize; 4] {
    let mut out = [usize::MAX; 4];
    let mut k = 0;
    while k < 4 {
        *state ^= *state >> 12;
        *state ^= *state << 25;
        *state ^= *state >> 27;
        let r = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n;
        if !out[..k].contains(&r) {
            out[k] = r;
            k += 1;
        }
    }
    out
}

/// A 4-point sample is degenerate when any three points are (nearly) collinear.
fn is_degenerate(p: &[Point2f; 4]) -> bool {
    let area2 = |a: Point2f, b: Point2f, c: Point2f| {
        (f64::from(b.x - a.x) * f64::from(c.y - a.y) - f64::from(b.y - a.y) * f64::from(c.x - a.x))
            .abs()
    };
    [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
        .iter()
        .any(|&(i, j, k)| area2(p[i], p[j], p[k]) < 1e-3)
}

/// Hartley normalization: translate the centroid to the origin and scale mean distance to sqrt(2).
fn normalizer(pts: &[Point2f]) -> Homography {
    let n = pts.len() as f64;
    let (mx, my) = pts.iter().fold((0.0, 0.0), |(x, y), p| {
        (x + f64::from(p.x) / n, y + f64::from(p.y) / n)
    });
    let mean_dist = pts
        .iter()
        .map(|p| (f64::from(p.x) - mx).hypot(f64::from(p.y) - my))
        .sum::<f64>()
        / n;
    let s = if mean_dist > 1e-12 {
        std::f64::consts::SQRT_2 / mean_dist
    } else {
        1.0
    };
    Homography::from_rows([[s, 0.0, -s * mx], [0.0, s, -s * my], [0.0, 0.0, 1.0]])
}

/// Least-squares DLT with `h33 = 1` on normalized coordinates (exact for 4 points).
fn fit_dlt(src: &[Point2f], dst: &[Point2f]) -> Option<Homography> {
    let (ts, td) = (normalizer(src), normalizer(dst));
    let mut ata = [[0.0_f64; 8]; 8];
    let mut atb = [0.0_f64; 8];
    for (&s, &d) in src.iter().zip(dst) {
        let s = ts.apply(s)?;
        let d = td.apply(d)?;
        let (x, y, u, v) = (
            f64::from(s.x),
            f64::from(s.y),
            f64::from(d.x),
            f64::from(d.y),
        );
        let rows = [
            ([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u),
            ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v),
        ];
        for (a, b) in rows {
            for i in 0..8 {
                atb[i] += a[i] * b;
                for j in 0..8 {
                    ata[i][j] += a[i] * a[j];
                }
            }
        }
    }
    let h = solve_8(ata, atb)?;
    let hn = Homography::from_rows([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]);
    Some(td.inverse()?.compose(&hn).compose(&ts))
}

/// Gaussian elimination with partial pivoting; `None` if the system is (near) singular.
fn solve_8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let pivot = (col..8).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..8 {
            let f = a[row][col] / a[col][col];
            for k in col..8 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 8];
    for row in (0..8).rev() {
        let tail: f64 = ((row + 1)..8).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}
