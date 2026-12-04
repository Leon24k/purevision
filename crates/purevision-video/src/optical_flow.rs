//! Pyramidal Lucas-Kanade sparse optical flow tracker.

use purevision_core::{Gray8, ImageView, Point2f, Result, VisionError};
use purevision_imgproc::build_gaussian_pyramid;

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
}

impl Default for LkParams {
    fn default() -> Self {
        Self {
            win_radius: 7,
            pyramid_levels: 3,
            max_iters: 20,
            epsilon: 0.01,
            min_eig_threshold: 1e-4,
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
    /// `true` if the point was successfully tracked.
    pub status: bool,
    /// Mean absolute intensity residual over the tracking patch (lower is better).
    pub error: f32,
}

/// Tracks sparse 2D points from `prev` to `next` using Pyramidal Lucas-Kanade optical flow.
pub fn calc_optical_flow_pyr_lk(
    prev: ImageView<'_, Gray8>,
    next: ImageView<'_, Gray8>,
    prev_pts: &[Point2f],
    params: LkParams,
) -> Result<Vec<FlowPoint>> {
    if prev.size() != next.size() {
        return Err(VisionError::DimensionMismatch {
            expected_w: prev.width(),
            expected_h: prev.height(),
            actual_w: next.width(),
            actual_h: next.height(),
        });
    }
    if params.win_radius == 0 || params.pyramid_levels == 0 {
        return Err(VisionError::InvalidParameter {
            name: "win_radius/pyramid_levels",
            reason: "must be >= 1",
        });
    }

    if prev_pts.is_empty() {
        return Ok(Vec::new());
    }

    let prev_pyr = build_gaussian_pyramid(prev, params.pyramid_levels)?;
    let next_pyr = build_gaussian_pyramid(next, params.pyramid_levels)?;
    let actual_levels = prev_pyr.len().min(next_pyr.len());

    let mut results = Vec::with_capacity(prev_pts.len());

    for &pt in prev_pts {
        let mut flow = Point2f::new(0.0, 0.0);
        let mut ok = true;
        let mut last_err = f32::MAX;

        for level in (0..actual_levels).rev() {
            let scale = 1.0 / ((1_usize << level) as f32);
            let p_lvl = Point2f::new(pt.x * scale, pt.y * scale);
            let img_prev = prev_pyr[level].as_view();
            let img_next = next_pyr[level].as_view();

            if level < actual_levels - 1 {
                flow.x *= 2.0;
                flow.y *= 2.0;
            }

            if let Some(err) = track_single_level(img_prev, img_next, p_lvl, &mut flow, params) {
                last_err = err;
            } else {
                ok = false;
                break;
            }
        }

        let next_pt = Point2f::new(pt.x + flow.x, pt.y + flow.y);
        let in_bounds = next_pt.x >= 0.0
            && next_pt.y >= 0.0
            && next_pt.x < (next.width() as f32)
            && next_pt.y < (next.height() as f32);

        results.push(FlowPoint {
            prev: pt,
            next: next_pt,
            status: ok && in_bounds,
            error: if ok && in_bounds { last_err } else { f32::MAX },
        });
    }

    Ok(results)
}

fn track_single_level(
    prev: ImageView<'_, Gray8>,
    next: ImageView<'_, Gray8>,
    pt: Point2f,
    flow: &mut Point2f,
    params: LkParams,
) -> Option<f32> {
    let r = params.win_radius as isize;
    let w = prev.width() as f32;
    let h = prev.height() as f32;

    // Ensure patch stays inside bounds for gradient sampling
    let margin = (params.win_radius + 1) as f32;
    if pt.x < margin || pt.y < margin || pt.x >= w - margin || pt.y >= h - margin {
        return None;
    }

    let win_len = (2 * params.win_radius + 1) * (2 * params.win_radius + 1);
    let mut patch_i = Vec::with_capacity(win_len);
    let mut patch_ix = Vec::with_capacity(win_len);
    let mut patch_iy = Vec::with_capacity(win_len);

    // Precompute spatial gradient matrix G = [[gxx, gxy], [gxy, gyy]] in prev frame
    let mut gxx = 0.0_f32;
    let mut gyy = 0.0_f32;
    let mut gxy = 0.0_f32;

    for dy in -r..=r {
        for dx in -r..=r {
            let sx = pt.x + dx as f32;
            let sy = pt.y + dy as f32;
            let val = bilinear(prev, sx, sy);
            let ix = 0.5 * (bilinear(prev, sx + 1.0, sy) - bilinear(prev, sx - 1.0, sy));
            let iy = 0.5 * (bilinear(prev, sx, sy + 1.0) - bilinear(prev, sx, sy - 1.0));
            patch_i.push(val);
            patch_ix.push(ix);
            patch_iy.push(iy);
            gxx += ix * ix;
            gyy += iy * iy;
            gxy += ix * iy;
        }
    }

    let det = gxx * gyy - gxy * gxy;
    let trace = gxx + gyy;
    let min_eig = 0.5 * (trace - ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).sqrt());
    let norm_min_eig = min_eig / (win_len as f32 * 255.0 * 255.0);
    if det.abs() < 1e-6 || norm_min_eig < params.min_eig_threshold {
        return None;
    }
    let inv_det = 1.0 / det;

    let mut mean_abs_err = f32::MAX;
    let eps_sq = params.epsilon * params.epsilon;

    for _ in 0..params.max_iters {
        let nx_c = pt.x + flow.x;
        let ny_c = pt.y + flow.y;
        if nx_c < margin || ny_c < margin || nx_c >= w - margin || ny_c >= h - margin {
            return None;
        }

        let mut bx = 0.0_f32;
        let mut by = 0.0_f32;
        let mut abs_err_sum = 0.0_f32;

        let mut idx = 0;
        for dy in -r..=r {
            for dx in -r..=r {
                let j_val = bilinear(next, nx_c + dx as f32, ny_c + dy as f32);
                let dt = patch_i[idx] - j_val;
                abs_err_sum += dt.abs();
                bx += dt * patch_ix[idx];
                by += dt * patch_iy[idx];
                idx += 1;
            }
        }

        let step_x = (gyy * bx - gxy * by) * inv_det;
        let step_y = (-gxy * bx + gxx * by) * inv_det;

        flow.x += step_x;
        flow.y += step_y;
        mean_abs_err = abs_err_sum / (win_len as f32);

        if step_x * step_x + step_y * step_y < eps_sq {
            break;
        }
    }

    Some(mean_abs_err)
}

#[inline]
fn bilinear(img: ImageView<'_, Gray8>, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(img.width() - 1);
    let y1 = (y0 + 1).min(img.height() - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let r0 = img.row(y0);
    let r1 = img.row(y1);
    let v00 = f32::from(r0[x0]);
    let v10 = f32::from(r0[x1]);
    let v01 = f32::from(r1[x0]);
    let v11 = f32::from(r1[x1]);

    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}
