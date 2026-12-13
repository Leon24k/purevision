//! Multi-scale ORB: oriented FAST keypoints ranked by Harris response + rotated BRIEF descriptors.

use purevision_core::{Gray8, Image, ImageView, Point2f, Result, VisionError};
use purevision_imgproc::{Interpolation, gaussian_blur, resize};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{BinaryDescriptor, KeyPoint, compute_rbrief_descriptors, detect_fast};

/// Keypoints closer than this to a level's border are dropped (rotated BRIEF patch reach).
const BORDER: usize = 16;

/// Configuration for [`detect_and_compute_orb`].
#[derive(Debug, Clone, Copy)]
pub struct OrbParams {
    /// Maximum number of keypoints returned across all pyramid levels.
    pub max_features: usize,
    /// Downscale ratio between consecutive pyramid levels (must be `> 1.0`).
    pub scale_factor: f32,
    /// Number of pyramid levels.
    pub levels: usize,
    /// FAST-9 intensity threshold.
    pub fast_threshold: u8,
}

impl Default for OrbParams {
    fn default() -> Self {
        Self {
            max_features: 500,
            scale_factor: 1.2,
            levels: 8,
            fast_threshold: 20,
        }
    }
}

/// Detects multi-scale ORB keypoints and computes their 256-bit rotated BRIEF descriptors.
///
/// Per level: FAST-9 with non-max suppression, Harris ranking with a per-level quota (more
/// features on finer levels), intensity-centroid orientation, and rBRIEF on a Gaussian-smoothed
/// image. Returned keypoints are in level-0 coordinates with `octave`, `size`, and `angle` set.
/// Levels are processed in parallel when the `parallel` feature is enabled.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_features::{OrbParams, detect_and_compute_orb, match_hamming};
///
/// let mut img = Image::<Gray8>::new(128, 128)?;
/// for y in 0..128 {
///     for x in 0..128 {
///         img.row_mut(y)[x] = if (x / 16 + y / 24) % 2 == 0 { 30 } else { 220 };
///     }
/// }
/// let (kps, descs) = detect_and_compute_orb(img.as_view(), OrbParams::default())?;
/// assert_eq!(kps.len(), descs.len());
/// let matches = match_hamming(&descs, &descs, 0, None);
/// assert_eq!(matches.len(), descs.len());
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn detect_and_compute_orb(
    src: ImageView<'_, Gray8>,
    params: OrbParams,
) -> Result<(Vec<KeyPoint>, Vec<BinaryDescriptor>)> {
    if !(params.scale_factor > 1.0 && params.scale_factor.is_finite()) || params.levels == 0 {
        return Err(VisionError::InvalidParameter {
            name: "scale_factor/levels",
            reason: "require scale_factor > 1.0 and levels >= 1",
        });
    }

    // Pyramid: each level is resized from the previous one (small steps keep bilinear alias-free).
    let mut pyramid = vec![(1.0_f32, src.to_owned_image())];
    for _ in 1..params.levels {
        let (scale, prev) = pyramid.last().expect("non-empty");
        let scale = scale * params.scale_factor;
        let w = (src.width() as f32 / scale).round() as usize;
        let h = (src.height() as f32 / scale).round() as usize;
        if w <= 2 * BORDER || h <= 2 * BORDER {
            break;
        }
        let next = resize(prev.as_view(), w, h, Interpolation::Bilinear)?;
        pyramid.push((scale, next));
    }

    // Per-level quota: geometric series in 1/scale_factor summing to max_features.
    let factor = 1.0 / params.scale_factor;
    let n = pyramid.len();
    let first = params.max_features as f32 * (1.0 - factor) / (1.0 - factor.powi(n as i32));
    let mut quotas: Vec<usize> = (0..n)
        .map(|i| (first * factor.powi(i as i32)).round() as usize)
        .collect();
    let assigned: usize = quotas[..n - 1].iter().sum();
    quotas[n - 1] = params.max_features.saturating_sub(assigned);

    let run = |(octave, ((scale, img), quota)): (usize, (&(f32, Image<Gray8>), usize))| {
        process_level(img, *scale, octave as u32, quota, params.fast_threshold)
    };
    #[cfg(feature = "parallel")]
    let per_level: Vec<LevelOutput> = pyramid
        .par_iter()
        .zip(quotas)
        .enumerate()
        .map(run)
        .collect::<Result<_>>()?;
    #[cfg(not(feature = "parallel"))]
    let per_level: Vec<LevelOutput> = pyramid
        .iter()
        .zip(quotas)
        .enumerate()
        .map(run)
        .collect::<Result<_>>()?;

    let mut kps = Vec::new();
    let mut descs = Vec::new();
    for (k, d) in per_level {
        kps.extend(k);
        descs.extend(d);
    }
    Ok((kps, descs))
}

type LevelOutput = (Vec<KeyPoint>, Vec<BinaryDescriptor>);

fn process_level(
    img: &Image<Gray8>,
    scale: f32,
    octave: u32,
    quota: usize,
    fast_threshold: u8,
) -> Result<LevelOutput> {
    let view = img.as_view();
    let (w, h) = (img.width(), img.height());
    let mut kps: Vec<KeyPoint> = detect_fast(view, fast_threshold, true)?
        .into_iter()
        .filter(|kp| {
            let (x, y) = (kp.pt.x as usize, kp.pt.y as usize);
            x >= BORDER && y >= BORDER && x < w - BORDER && y < h - BORDER
        })
        .collect();
    // Like OpenCV: keep the 2 * quota strongest FAST corners, then rank those by the (much
    // costlier) Harris response.
    if kps.len() > 2 * quota && quota > 0 {
        kps.select_nth_unstable_by(2 * quota, |a, b| b.response.total_cmp(&a.response));
        kps.truncate(2 * quota);
    }
    for kp in &mut kps {
        kp.response = harris_response(view, kp.pt.x as usize, kp.pt.y as usize);
    }
    kps.sort_by(|a, b| b.response.total_cmp(&a.response));
    kps.truncate(quota);

    // ORB smooths before the binary intensity tests to make them robust to noise.
    let smoothed = gaussian_blur(view, 2.0)?;
    let (mut kept, descs) = compute_rbrief_descriptors(smoothed.as_view(), &kps);
    for kp in &mut kept {
        kp.pt = Point2f::new(kp.pt.x * scale, kp.pt.y * scale);
        kp.size = 31.0 * scale;
        kp.octave = octave;
    }
    Ok((kept, descs))
}

/// Harris corner response `det(M) - 0.04 * trace(M)^2` over a 7x7 block of Sobel gradients.
/// Caller guarantees a 4 px margin around `(x, y)`.
fn harris_response(img: ImageView<'_, Gray8>, x: usize, y: usize) -> f32 {
    // Integer Sobel over the 9x9 neighborhood rows; sums stay far below i64 limits.
    let rows: [&[u8]; 9] = std::array::from_fn(|i| &img.row(y + i - 4)[x - 4..=x + 4]);
    let (mut sxx, mut syy, mut sxy) = (0_i64, 0_i64, 0_i64);
    for r in 1..8 {
        let (top, mid, bot) = (rows[r - 1], rows[r], rows[r + 1]);
        for c in 1..8 {
            let at = |row: &[u8], i: usize| i32::from(row[i]);
            let ix = (at(top, c + 1) + 2 * at(mid, c + 1) + at(bot, c + 1))
                - (at(top, c - 1) + 2 * at(mid, c - 1) + at(bot, c - 1));
            let iy = (at(bot, c - 1) + 2 * at(bot, c) + at(bot, c + 1))
                - (at(top, c - 1) + 2 * at(top, c) + at(top, c + 1));
            sxx += i64::from(ix * ix);
            syy += i64::from(iy * iy);
            sxy += i64::from(ix * iy);
        }
    }
    let (sxx, syy, sxy) = (sxx as f32, syy as f32, sxy as f32);
    let trace = sxx + syy;
    sxx * syy - sxy * sxy - 0.04 * trace * trace
}
