//! Robust homography estimation: normalized DLT + RANSAC + Levenberg-Marquardt nonlinear refinement.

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
    // Refit on all inliers (twice: the refined model can admit a few more inliers), then finish
    // with Levenberg-Marquardt minimization of true geometric reprojection error (like OpenCV).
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
    {
        let inl = inlier_mask(&h, src, dst, thresh_sq);
        let (s, d): (Vec<_>, Vec<_>) = (0..n).filter(|&i| inl[i]).map(|i| (src[i], dst[i])).unzip();
        if s.len() >= 4 {
            h = refine_homography_lm(&h, &s, &d, 10);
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

/// Refines an initial [`Homography`] by minimizing the true geometric reprojection error
/// `sum ||pi(H * src[i]) - dst[i]||^2` via damped Levenberg-Marquardt in Hartley-normalized
/// coordinates.
///
/// Called automatically by [`find_homography`], and also exposed for refining manual estimates.
#[allow(clippy::too_many_lines)]
pub fn refine_homography_lm(
    initial: &Homography,
    src: &[Point2f],
    dst: &[Point2f],
    max_iters: usize,
) -> Homography {
    if src.len() != dst.len() || src.len() < 4 || max_iters == 0 {
        return initial.normalized();
    }
    let (ts, td) = (normalizer(src), normalizer(dst));
    let (Some(ts_inv), Some(td_inv)) = (ts.inverse(), td.inverse()) else {
        return initial.normalized();
    };
    let hn = td.compose(initial).compose(&ts_inv).normalized();
    if !hn.m[2][2].is_finite() || hn.m[2][2].abs() < 1e-12 {
        return initial.normalized();
    }

    let mut pairs = Vec::with_capacity(src.len());
    for (&s, &d) in src.iter().zip(dst) {
        if let (Some(sn), Some(dn)) = (ts.apply(s), td.apply(d)) {
            pairs.push((
                f64::from(sn.x),
                f64::from(sn.y),
                f64::from(dn.x),
                f64::from(dn.y),
            ));
        }
    }
    if pairs.len() < 4 {
        return initial.normalized();
    }

    let mut p = [
        hn.m[0][0], hn.m[0][1], hn.m[0][2], hn.m[1][0], hn.m[1][1], hn.m[1][2], hn.m[2][0],
        hn.m[2][1],
    ];

    let eval_cost = |p: &[f64; 8]| -> f64 {
        let mut sum = 0.0;
        for &(x, y, u, v) in &pairs {
            let w = p[6] * x + p[7] * y + 1.0;
            if w.abs() < 1e-12 {
                return f64::INFINITY;
            }
            let du = (p[0] * x + p[1] * y + p[2]) / w - u;
            let dv = (p[3] * x + p[4] * y + p[5]) / w - v;
            sum += du * du + dv * dv;
        }
        sum
    };

    let mut cost = eval_cost(&p);
    if !cost.is_finite() {
        return initial.normalized();
    }

    let mut lambda = 1e-3_f64;
    for _ in 0..max_iters {
        let mut jtj = [[0.0_f64; 8]; 8];
        let mut jtr = [0.0_f64; 8];

        for &(x, y, u, v) in &pairs {
            let w = p[6] * x + p[7] * y + 1.0;
            if w.abs() < 1e-12 {
                continue;
            }
            let inv_w = 1.0 / w;
            let u_hat = (p[0] * x + p[1] * y + p[2]) * inv_w;
            let v_hat = (p[3] * x + p[4] * y + p[5]) * inv_w;
            let ru = u_hat - u;
            let rv = v_hat - v;

            let ju = [
                x * inv_w,
                y * inv_w,
                inv_w,
                0.0,
                0.0,
                0.0,
                -u_hat * x * inv_w,
                -u_hat * y * inv_w,
            ];
            let jv = [
                0.0,
                0.0,
                0.0,
                x * inv_w,
                y * inv_w,
                inv_w,
                -v_hat * x * inv_w,
                -v_hat * y * inv_w,
            ];

            for i in 0..8 {
                jtr[i] -= ju[i] * ru + jv[i] * rv;
                for j in i..8 {
                    jtj[i][j] += ju[i] * ju[j] + jv[i] * jv[j];
                }
            }
        }
        for i in 0..8 {
            for j in 0..i {
                jtj[i][j] = jtj[j][i];
            }
        }

        let mut accepted = false;
        for _ in 0..6 {
            let mut a = jtj;
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += lambda * row[i].abs().max(1e-6);
            }
            if let Some(dp) = solve_8(a, jtr) {
                let mut cand = p;
                let mut step_sq = 0.0;
                for i in 0..8 {
                    cand[i] += dp[i];
                    step_sq += dp[i] * dp[i];
                }
                let cand_cost = eval_cost(&cand);
                if cand_cost < cost {
                    let rel = (cost - cand_cost) / cost.max(1e-12);
                    p = cand;
                    cost = cand_cost;
                    lambda = (lambda * 0.3).max(1e-12);
                    accepted = true;
                    if step_sq < 1e-16 || rel < 1e-11 {
                        let out = Homography::from_rows([
                            [p[0], p[1], p[2]],
                            [p[3], p[4], p[5]],
                            [p[6], p[7], 1.0],
                        ]);
                        return td_inv.compose(&out).compose(&ts).normalized();
                    }
                    break;
                }
            }
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
        }
        if !accepted {
            break;
        }
    }

    let out = Homography::from_rows([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]]);
    td_inv.compose(&out).compose(&ts).normalized()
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
