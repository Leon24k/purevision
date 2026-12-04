//! Shi-Tomasi minimum-eigenvalue corner detector (`good_features_to_track`).

use purevision_core::{Gray8, ImageView, Point2f, Result, VisionError};
use purevision_imgproc::sobel_gradients;

use crate::KeyPoint;

/// Configuration parameters for [`good_features_to_track`].
#[derive(Debug, Clone, Copy)]
pub struct ShiTomasiParams {
    /// Maximum number of strongest corners to return.
    pub max_corners: usize,
    /// Minimum accepted corner quality as a fraction of the strongest corner (`0.0 < q < 1.0`).
    pub quality_level: f32,
    /// Minimum Euclidean distance in pixels between returned corners.
    pub min_distance: f32,
    /// Half-size of the structure-tensor integration window (window is `2 * block_radius + 1`).
    pub block_radius: usize,
}

impl Default for ShiTomasiParams {
    fn default() -> Self {
        Self {
            max_corners: 200,
            quality_level: 0.01,
            min_distance: 8.0,
            block_radius: 1,
        }
    }
}

/// Detects strong trackable corners using the Shi-Tomasi minimum-eigenvalue criterion.
///
/// Ideal for initializing sparse Lucas-Kanade optical flow tracks.
pub fn good_features_to_track(
    src: ImageView<'_, Gray8>,
    params: ShiTomasiParams,
) -> Result<Vec<KeyPoint>> {
    if params.max_corners == 0 {
        return Ok(Vec::new());
    }
    if !(0.0..1.0).contains(&params.quality_level) || params.quality_level <= 0.0 {
        return Err(VisionError::InvalidParameter {
            name: "quality_level",
            reason: "must be in (0.0, 1.0)",
        });
    }

    let w = src.width();
    let h = src.height();
    let r = params.block_radius.max(1);
    if w <= 2 * r + 2 || h <= 2 * r + 2 {
        return Ok(Vec::new());
    }

    let (gx, gy) = sobel_gradients(src)?;

    // Compute Shi-Tomasi response (minimum eigenvalue of the 2x2 structure tensor)
    let mut response = vec![0.0_f32; w * h];
    let mut max_resp = 0.0_f32;

    for y in r..(h - r) {
        for x in r..(w - r) {
            let mut sxx = 0.0_f32;
            let mut syy = 0.0_f32;
            let mut sxy = 0.0_f32;

            for wy in (y - r)..=(y + r) {
                let gx_row = gx.row(wy);
                let gy_row = gy.row(wy);
                for wx in (x - r)..=(x + r) {
                    let ix = gx_row[wx];
                    let iy = gy_row[wx];
                    sxx += ix * ix;
                    syy += iy * iy;
                    sxy += ix * iy;
                }
            }

            let trace = sxx + syy;
            let diff = sxx - syy;
            let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
            let min_eig = 0.5 * (trace - disc);
            if min_eig > 0.0 {
                response[y * w + x] = min_eig;
                if min_eig > max_resp {
                    max_resp = min_eig;
                }
            }
        }
    }

    if max_resp <= 0.0 {
        return Ok(Vec::new());
    }

    let cutoff = max_resp * params.quality_level;
    let mut candidates = Vec::new();

    // 3x3 local maxima above cutoff
    for y in (r + 1)..(h - r - 1) {
        for x in (r + 1)..(w - r - 1) {
            let v = response[y * w + x];
            if v < cutoff {
                continue;
            }
            let is_local_max = v >= response[(y - 1) * w + (x - 1)]
                && v >= response[(y - 1) * w + x]
                && v >= response[(y - 1) * w + (x + 1)]
                && v >= response[y * w + (x - 1)]
                && v > response[y * w + (x + 1)]
                && v > response[(y + 1) * w + (x - 1)]
                && v > response[(y + 1) * w + x]
                && v > response[(y + 1) * w + (x + 1)];
            if is_local_max {
                candidates.push(KeyPoint::new(x as f32, y as f32, v));
            }
        }
    }

    // Sort strongest-first and enforce min_distance
    candidates.sort_by(|a, b| b.response.total_cmp(&a.response));

    let min_dist_sq = params.min_distance * params.min_distance;
    let mut selected: Vec<KeyPoint> = Vec::with_capacity(params.max_corners.min(candidates.len()));

    'outer: for kp in candidates {
        if selected.len() >= params.max_corners {
            break;
        }
        for existing in &selected {
            if Point2f::distance_sq(kp.pt, existing.pt) < min_dist_sq {
                continue 'outer;
            }
        }
        selected.push(kp);
    }

    Ok(selected)
}
