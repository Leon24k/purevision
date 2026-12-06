//! Pyramidal Lucas-Kanade sparse optical flow tracker.

use purevision_core::{Gray8, Image, ImageView, Point2f, Result, VisionError};
use purevision_imgproc::build_gaussian_pyramid;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Configuration for [`calc_optical_flow_pyr_lk`].
#[derive(Debug, Clone, Copy)]
pub struct LkParams {
    /// Half-width of the integration window (window is `(2 * win_radius + 1)^2`).
    pub win_radius: usize,
    /// Number of Gaussian pyramid levels (e.g., `3` or `4`).
    pub pyramid_levels: usize,
    /// Maximum Gauss-Newton iterations per pyramid level.
    pub max_iters: usize,
    /// Subpixel displacement convergence threshold.
    pub epsilon: f32,
    /// Minimum eigenvalue threshold to reject flat/untrackable patches.
    pub min_eig_threshold: f32,
    /// Forward-backward check: when `Some(max)`, each point is tracked back from `next` to `prev`
    /// and rejected if it lands more than `max` pixels from where it started. Roughly doubles the
    /// cost, but removes most drifting / occluded tracks. `Some(1.0)` is a good default.
    pub fb_max_error: Option<f32>,
}

impl Default for LkParams {
    fn default() -> Self {
        Self {
            win_radius: 7,
            pyramid_levels: 3,
            max_iters: 20,
            epsilon: 0.01,
            min_eig_threshold: 1e-4,
            fb_max_error: None,
        }
    }
}

/// Tracking result for a single sparse feature point between two frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowPoint {
    /// Position in the previous frame.
    pub prev: Point2f,
    /// Estimated position in the next frame.
    pub next: Point2f,
    /// `true` if the point was successfully tracked (and passed the forward-backward check, if enabled).
    pub status: bool,
    /// Mean absolute intensity residual over the tracking patch (lower is better; `f32::MAX` on failure).
    pub error: f32,
}

/// Tracks sparse 2D points from `prev` to `next` using Pyramidal Lucas-Kanade optical flow.
///
/// Builds both pyramids on every call. In a video loop prefer
/// [`calc_optical_flow_pyr_lk_from_pyramids`] and reuse the previous frame's pyramid.
pub fn calc_optical_flow_pyr_lk(
    prev: ImageView<'_, Gray8>,
    next: ImageView<'_, Gray8>,
    prev_pts: &[Point2f],
    params: LkParams,
) -> Result<Vec<FlowPoint>> {
    check_sizes(prev, next)?;
    if prev_pts.is_empty() {
        return Ok(Vec::new());
    }
    let levels = params.pyramid_levels.max(1);
    let prev_pyr = build_gaussian_pyramid(prev, levels)?;
    let next_pyr = build_gaussian_pyramid(next, levels)?;
    calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, prev_pts, params)
}

/// Tracks sparse points between two pre-built Gaussian pyramids (level 0 = full resolution),
/// e.g. from [`build_gaussian_pyramid_into`](purevision_imgproc::build_gaussian_pyramid_into).
///
/// Uses `min(prev_pyr.len(), next_pyr.len(), params.pyramid_levels)` levels. Points are tracked in
/// parallel when the `parallel` feature is enabled.
///
/// ```
/// use purevision_core::{Gray8, Image, Point2f};
/// use purevision_imgproc::build_gaussian_pyramid_into;
/// use purevision_video::{LkParams, calc_optical_flow_pyr_lk_from_pyramids};
///
/// let frame = |shift: usize| {
///     let mut img = Image::<Gray8>::new(64, 64).unwrap();
///     for y in 0..64 {
///         for x in 0..64 {
///             let (u, v) = ((x + 64 - shift) as f32, y as f32);
///             img.row_mut(y)[x] = (128.0 + 60.0 * (u * 0.3).sin() * (v * 0.25).cos()) as u8;
///         }
///     }
///     img
/// };
/// let (mut prev_pyr, mut next_pyr) = (Vec::new(), Vec::new());
/// build_gaussian_pyramid_into(frame(0).as_view(), 3, &mut prev_pyr)?;
/// build_gaussian_pyramid_into(frame(2).as_view(), 3, &mut next_pyr)?;
///
/// let flow = calc_optical_flow_pyr_lk_from_pyramids(
///     &prev_pyr, &next_pyr, &[Point2f::new(32.0, 32.0)], LkParams::default())?;
/// assert!(flow[0].status);
/// assert!((flow[0].next.x - 34.0).abs() < 0.5);
///
/// // Next frame: the old `next` pyramid becomes `prev`, no rebuild needed.
/// std::mem::swap(&mut prev_pyr, &mut next_pyr);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn calc_optical_flow_pyr_lk_from_pyramids(
    prev_pyr: &[Image<Gray8>],
    next_pyr: &[Image<Gray8>],
    prev_pts: &[Point2f],
    params: LkParams,
) -> Result<Vec<FlowPoint>> {
    let (Some(prev0), Some(next0)) = (prev_pyr.first(), next_pyr.first()) else {
        return Err(VisionError::InvalidParameter {
            name: "prev_pyr/next_pyr",
            reason: "pyramids must contain at least one level",
        });
    };
    check_sizes(prev0.as_view(), next0.as_view())?;
    if params.win_radius == 0 || params.pyramid_levels == 0 {
        return Err(VisionError::InvalidParameter {
            name: "win_radius/pyramid_levels",
            reason: "must be >= 1",
        });
    }
    let levels = prev_pyr
        .len()
        .min(next_pyr.len())
        .min(params.pyramid_levels);
    let (prev_pyr, next_pyr) = (&prev_pyr[..levels], &next_pyr[..levels]);

    let track = |&pt: &Point2f| {
        let mut fp = track_point(prev_pyr, next_pyr, pt, params);
        if let Some(max_err) = params.fb_max_error
            && fp.status
        {
            let back = track_point(next_pyr, prev_pyr, fp.next, params);
            if !back.status || back.next.distance(pt) > max_err {
                fp.status = false;
                fp.error = f32::MAX;
            }
        }
        fp
    };

    #[cfg(feature = "parallel")]
    let out = prev_pts.par_iter().map(track).collect();
    #[cfg(not(feature = "parallel"))]
    let out = prev_pts.iter().map(track).collect();
    Ok(out)
}

fn check_sizes(prev: ImageView<'_, Gray8>, next: ImageView<'_, Gray8>) -> Result<()> {
    if prev.size() == next.size() {
        Ok(())
    } else {
        Err(VisionError::DimensionMismatch {
            expected_w: prev.width(),
            expected_h: prev.height(),
            actual_w: next.width(),
            actual_h: next.height(),
        })
    }
}

fn track_point(
    prev_pyr: &[Image<Gray8>],
    next_pyr: &[Image<Gray8>],
    pt: Point2f,
    params: LkParams,
) -> FlowPoint {
    let levels = prev_pyr.len();
    let mut flow = Point2f::new(0.0, 0.0);
    let mut result = None;

    for level in (0..levels).rev() {
        let scale = 1.0 / ((1_usize << level) as f32);
        if level + 1 < levels {
            flow.x *= 2.0;
            flow.y *= 2.0;
        }
        let p_lvl = Point2f::new(pt.x * scale, pt.y * scale);
        result = track_single_level(
            prev_pyr[level].as_view(),
            next_pyr[level].as_view(),
            p_lvl,
            flow,
            params,
        );
        // A coarse level can fail (patch near the border, flat at low resolution); keep the current
        // estimate and let finer levels refine it. Only the full-resolution level is decisive.
        if let Some((f, _)) = result {
            flow = f;
        }
    }

    let next = Point2f::new(pt.x + flow.x, pt.y + flow.y);
    let (w, h) = (prev_pyr[0].width() as f32, prev_pyr[0].height() as f32);
    let in_bounds = next.x >= 0.0 && next.y >= 0.0 && next.x < w && next.y < h;
    match result {
        Some((_, err)) if in_bounds => FlowPoint {
            prev: pt,
            next,
            status: true,
            error: err,
        },
        _ => FlowPoint {
            prev: pt,
            next,
            status: false,
            error: f32::MAX,
        },
    }
}

/// Bilinear sampling weights shared by every pixel of a patch (patch offsets are integers, so all
/// samples have the same fractional position).
#[derive(Clone, Copy)]
struct Bilinear {
    x0: usize,
    y0: usize,
    w: [f32; 4],
}

impl Bilinear {
    fn at(x: f32, y: f32) -> Self {
        let (fx0, fy0) = (x.floor(), y.floor());
        let (fx, fy) = (x - fx0, y - fy0);
        Self {
            x0: fx0 as usize,
            y0: fy0 as usize,
            w: [
                (1.0 - fx) * (1.0 - fy),
                fx * (1.0 - fy),
                (1.0 - fx) * fy,
                fx * fy,
            ],
        }
    }

    /// Samples the image at `(x0 + dx, y0 + dy)`. Caller guarantees the 2x2 support is in bounds.
    #[inline]
    fn sample(&self, img: ImageView<'_, Gray8>, dx: usize, dy: usize) -> f32 {
        let (x, y) = (self.x0 + dx, self.y0 + dy);
        let (r0, r1) = (img.row(y), img.row(y + 1));
        self.w[0] * f32::from(r0[x])
            + self.w[1] * f32::from(r0[x + 1])
            + self.w[2] * f32::from(r1[x])
            + self.w[3] * f32::from(r1[x + 1])
    }
}

/// Runs Gauss-Newton LK at one pyramid level starting from `flow`.
/// Returns the refined flow and mean absolute residual, or `None` if untrackable.
fn track_single_level(
    prev: ImageView<'_, Gray8>,
    next: ImageView<'_, Gray8>,
    pt: Point2f,
    mut flow: Point2f,
    params: LkParams,
) -> Option<(Point2f, f32)> {
    let r = params.win_radius;
    let (w, h) = (prev.width(), prev.height());
    if w < 2 * r + 4 || h < 2 * r + 4 {
        return None;
    }
    // The patch (+1 px for central differences, +1 px for the bilinear support) must stay inside.
    let lo = (r + 1) as f32;
    let (hi_x, hi_y) = ((w - r - 2) as f32, (h - r - 2) as f32);
    let inside = |x: f32, y: f32| x >= lo && y >= lo && x < hi_x && y < hi_y;
    if !inside(pt.x, pt.y) {
        return None;
    }

    // Sample the (2r+3)^2 neighborhood once, then derive intensities and central-difference gradients.
    let side = 2 * r + 1;
    let ext = side + 2;
    let b = Bilinear::at(pt.x - lo, pt.y - lo);
    let mut grid = vec![0.0_f32; ext * ext];
    for gy in 0..ext {
        for gx in 0..ext {
            grid[gy * ext + gx] = b.sample(prev, gx, gy);
        }
    }

    let win_len = side * side;
    let mut patch = Vec::with_capacity(win_len);
    let (mut gxx, mut gyy, mut gxy) = (0.0_f32, 0.0_f32, 0.0_f32);
    for py in 1..=side {
        for px in 1..=side {
            let c = py * ext + px;
            let ix = 0.5 * (grid[c + 1] - grid[c - 1]);
            let iy = 0.5 * (grid[c + ext] - grid[c - ext]);
            patch.push((grid[c], ix, iy));
            gxx += ix * ix;
            gyy += iy * iy;
            gxy += ix * iy;
        }
    }

    let det = gxx * gyy - gxy * gxy;
    let min_eig = 0.5 * (gxx + gyy - ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).sqrt());
    if det.abs() < 1e-6 || min_eig / (win_len as f32 * 255.0 * 255.0) < params.min_eig_threshold {
        return None;
    }
    let inv_det = 1.0 / det;
    let eps_sq = params.epsilon * params.epsilon;
    let rf = r as f32;
    let mut mean_abs_err = f32::MAX;

    for _ in 0..params.max_iters {
        let (cx, cy) = (pt.x + flow.x, pt.y + flow.y);
        if !inside(cx, cy) {
            return None;
        }
        let nb = Bilinear::at(cx - rf, cy - rf);
        let (mut bx, mut by, mut abs_err) = (0.0_f32, 0.0_f32, 0.0_f32);
        let mut it = patch.iter();
        for py in 0..side {
            for px in 0..side {
                let &(i, ix, iy) = it.next().expect("patch has side*side entries");
                let dt = i - nb.sample(next, px, py);
                abs_err += dt.abs();
                bx += dt * ix;
                by += dt * iy;
            }
        }

        let step_x = (gyy * bx - gxy * by) * inv_det;
        let step_y = (gxx * by - gxy * bx) * inv_det;
        flow.x += step_x;
        flow.y += step_y;
        mean_abs_err = abs_err / win_len as f32;
        if step_x * step_x + step_y * step_y < eps_sq {
            break;
        }
    }

    Some((flow, mean_abs_err))
}
