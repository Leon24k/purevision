//! Standard Hough transform for straight lines.

use purevision_core::{Gray8, ImageView, Result, VisionError, dispatch};

/// A line `x * cos(theta) + y * sin(theta) = rho` found by [`hough_lines`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoughLine {
    /// Signed distance from the image origin (top-left corner) to the line, in pixels.
    pub rho: f32,
    /// Angle of the line's normal in radians, in `0..PI` (`0` is a vertical line).
    pub theta: f32,
    /// Number of edge pixels that voted for this line.
    pub votes: u32,
}

/// Finds straight lines in a binary edge image (non-zero pixels are edges, typically the output
/// of [`canny()`](crate::canny())).
///
/// `rho_step` (pixels) and `theta_step` (radians) set the accumulator resolution; a line is
/// reported when it collects more than `threshold` votes and is a local maximum of the
/// accumulator. Lines are returned strongest first, in the same `(rho, theta)` convention as
/// `OpenCV`'s `HoughLines`.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_imgproc::hough_lines;
///
/// let mut edges = Image::<Gray8>::new(100, 80)?;
/// edges.row_mut(30).fill(255); // horizontal line y = 30
/// let lines = hough_lines(edges.as_view(), 1.0, std::f32::consts::PI / 180.0, 60)?;
/// assert!((lines[0].rho - 30.0).abs() <= 1.0);
/// assert!((lines[0].theta - std::f32::consts::FRAC_PI_2).abs() < 0.02);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn hough_lines(
    edges: ImageView<'_, Gray8>,
    rho_step: f32,
    theta_step: f32,
    threshold: u32,
) -> Result<Vec<HoughLine>> {
    let valid = |v: f32| v.is_finite() && v > 0.0;
    if !valid(rho_step) || !valid(theta_step) || theta_step > std::f32::consts::PI {
        return Err(VisionError::InvalidParameter {
            name: "rho_step/theta_step",
            reason: "must be finite and > 0 (theta_step at most PI)",
        });
    }
    let (w, h) = (edges.width(), edges.height());
    let n_theta = ((std::f32::consts::PI / theta_step).round() as usize).max(1);
    // `rho` ranges over `-(w + h)..=(w + h)`; one guard bin on each side simplifies the peak scan.
    let max_rho = (w + h) as f32;
    let n_rho = (2.0 * max_rho / rho_step).ceil() as usize + 1;
    // The bin count is also bounded so that bin indices stay exact in `f32` (see `vote_indices`).
    let cells = (n_theta + 2)
        .checked_mul(n_rho + 2)
        .filter(|&c| c <= 1 << 28 && n_rho < 1 << 22)
        .ok_or(VisionError::InvalidParameter {
            name: "rho_step/theta_step",
            reason: "accumulator would be too large",
        })?;

    // Per angle: cos / sin scaled so that `x * cos + y * sin + offset` is the rho bin, and the
    // accumulator index of that angle's first bin.
    let stride = n_rho + 2;
    let (mut cos, mut sin, mut base) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..n_theta {
        let (s, c) = (t as f32 * theta_step).sin_cos();
        cos.push(c / rho_step);
        sin.push(s / rho_step);
        base.push(((t + 1) * stride + 1) as u32);
    }
    let offset = max_rho / rho_step;

    let mut acc = vec![0_u32; cells];
    let mut row_term = vec![0.0_f32; n_theta];
    let mut index = vec![0_u32; n_theta];
    for y in 0..h {
        let yf = y as f32;
        for (r, &s) in row_term.iter_mut().zip(&sin) {
            *r = yf * s + offset;
        }
        for (x, _) in edges.row(y).iter().enumerate().filter(|&(_, &e)| e != 0) {
            vote_indices(&mut index, x as f32, &cos, &row_term, &base);
            for &i in &index {
                acc[i as usize] += 1;
            }
        }
    }

    let mut lines = Vec::new();
    for t in 0..n_theta {
        for r in 0..n_rho {
            let i = (t + 1) * stride + r + 1;
            let v = acc[i];
            // Strict on one side so a plateau yields a single line.
            if v > threshold
                && v > acc[i - 1]
                && v >= acc[i + 1]
                && v > acc[i - stride]
                && v >= acc[i + stride]
            {
                lines.push(HoughLine {
                    rho: (r as f32 - max_rho / rho_step) * rho_step,
                    theta: t as f32 * theta_step,
                    votes: v,
                });
            }
        }
    }
    lines.sort_by_key(|l| std::cmp::Reverse(l.votes));
    Ok(lines)
}

/// Accumulator index of the bin each angle votes for: `base + round(x * cos + row_term)`.
fn vote_indices(index: &mut [u32], x: f32, cos: &[f32], row_term: &[f32], base: &[u32]) {
    // Adding 2^23 to a float in `0..2^23` leaves its rounded value in the mantissa bits: a
    // float-to-int conversion that vectorizes (a saturating `as` cast does not).
    const MAGIC: f32 = 8_388_608.0;
    dispatch(|| {
        let terms = cos.iter().zip(row_term).zip(base);
        for (i, ((&c, &r), &b)) in index.iter_mut().zip(terms) {
            *i = b + ((x * c + r + MAGIC).to_bits() & 0x7F_FFFF);
        }
    });
}
