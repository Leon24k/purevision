//! Histogram of Oriented Gradients (`HOG`, Dalal & Triggs, CVPR 2005) descriptor extraction.
//!
//! Computes dense, illumination-invariant gradient orientation histograms over overlapping
//! L2-Hys normalized blocks—ideal for classical ML classification (linear SVM) and patch matching.

use std::f32::consts::PI;

use purevision_core::{Gray8, ImageView, Result, VisionError};

/// Configuration for [`extract_hog`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HogParams {
    /// Width and height of a single histogram cell in pixels (default `8`).
    pub cell_size: usize,
    /// Block width and height in cells (default `2`, i.e. `16x16` pixels).
    pub block_size: usize,
    /// Step between adjacent blocks in cells (default `1`, i.e. 50% overlap).
    pub block_stride: usize,
    /// Number of unsigned orientation bins covering `0..180` degrees (default `9`).
    pub bins: usize,
    /// L2-Hys clipping threshold applied before re-normalization (default `0.2`).
    pub l2_hys_clip: f32,
}

impl Default for HogParams {
    fn default() -> Self {
        Self {
            cell_size: 8,
            block_size: 2,
            block_stride: 1,
            bins: 9,
            l2_hys_clip: 0.2,
        }
    }
}

/// Extracted dense HOG descriptor vector and its block grid geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct HogDescriptor {
    /// Flat descriptor vector of length `blocks_x * blocks_y * block_len`.
    pub values: Vec<f32>,
    /// Number of horizontal blocks.
    pub blocks_x: usize,
    /// Number of vertical blocks.
    pub blocks_y: usize,
    /// Number of floats per block (`block_size * block_size * bins`).
    pub block_len: usize,
}

impl HogDescriptor {
    /// Cosine similarity in `[-1.0, 1.0]` with another descriptor of the same length.
    pub fn cosine_similarity(&self, other: &Self) -> Option<f32> {
        if self.values.len() != other.values.len() || self.values.is_empty() {
            return None;
        }
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&a, &b) in self.values.iter().zip(&other.values) {
            let (a, b) = (f64::from(a), f64::from(b));
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let denom = (na * nb).sqrt();
        if denom > 0.0 {
            Some((dot / denom) as f32)
        } else {
            Some(0.0)
        }
    }

    /// Euclidean (L2) distance to another descriptor of the same length.
    pub fn l2_distance(&self, other: &Self) -> Option<f32> {
        if self.values.len() != other.values.len() {
            return None;
        }
        let sum: f64 = self
            .values
            .iter()
            .zip(&other.values)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
        Some(sum.sqrt() as f32)
    }
}

/// Extracts a dense Dalal-Triggs HOG descriptor from `src`.
///
/// The image must be at least `cell_size * block_size` in both width and height.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_features::{HogParams, extract_hog};
///
/// let mut img = Image::<Gray8>::new(64, 128)?;
/// for y in 0..128 {
///     for x in 0..64 {
///         img.row_mut(y)[x] = if x < 32 { 30 } else { 220 };
///     }
/// }
/// let hog = extract_hog(img.as_view(), HogParams::default())?;
/// // Standard Dalal-Triggs 64x128 pedestrian window: 7 x 15 blocks x 36 = 3780 features
/// assert_eq!(hog.values.len(), 3780);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn extract_hog(src: ImageView<'_, Gray8>, params: HogParams) -> Result<HogDescriptor> {
    if params.cell_size == 0
        || params.block_size == 0
        || params.block_stride == 0
        || params.bins == 0
    {
        return Err(VisionError::InvalidParameter {
            name: "params",
            reason: "cell_size, block_size, block_stride, and bins must all be >= 1",
        });
    }
    if !params.l2_hys_clip.is_finite() || params.l2_hys_clip <= 0.0 {
        return Err(VisionError::InvalidParameter {
            name: "l2_hys_clip",
            reason: "must be finite and > 0.0",
        });
    }

    let (w, h) = (src.width(), src.height());
    let cells_x = w / params.cell_size;
    let cells_y = h / params.cell_size;
    if cells_x < params.block_size || cells_y < params.block_size {
        return Err(VisionError::InvalidDimensions {
            width: w,
            height: h,
        });
    }

    let cell_hists = compute_cell_histograms(src, cells_x, cells_y, params.cell_size, params.bins);
    Ok(normalize_hog_blocks(&cell_hists, cells_x, cells_y, params))
}

fn compute_cell_histograms(
    src: ImageView<'_, Gray8>,
    cells_x: usize,
    cells_y: usize,
    cell_size: usize,
    bins: usize,
) -> Vec<f32> {
    let (w, h) = (src.width(), src.height());
    let bin_scale = bins as f32 / PI;
    let mut cell_hists = vec![0.0_f32; cells_y * cells_x * bins];
    let active_w = cells_x * cell_size;
    let active_h = cells_y * cell_size;

    for y in 0..active_h {
        let cy = y / cell_size;
        let row_m = src.row(y.saturating_sub(1));
        let row_c = src.row(y);
        let row_p = src.row((y + 1).min(h - 1));

        for x in 0..active_w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let gx = f32::from(row_c[xp]) - f32::from(row_c[xm]);
            let gy = f32::from(row_p[x]) - f32::from(row_m[x]);
            let mag = gx.hypot(gy);
            if mag <= 0.0 {
                continue;
            }

            let mut angle = gy.atan2(gx);
            if angle < 0.0 {
                angle += PI;
            }
            if angle >= PI {
                angle -= PI;
            }

            let fbin = angle * bin_scale;
            let b0 = (fbin.floor() as usize) % bins;
            let b1 = (b0 + 1) % bins;
            let frac = fbin - fbin.floor();

            let cx = x / cell_size;
            let base = (cy * cells_x + cx) * bins;
            cell_hists[base + b0] += mag * (1.0 - frac);
            cell_hists[base + b1] += mag * frac;
        }
    }
    cell_hists
}

fn normalize_hog_blocks(
    cell_hists: &[f32],
    cells_x: usize,
    cells_y: usize,
    params: HogParams,
) -> HogDescriptor {
    const EPS: f32 = 1e-6;
    let bins = params.bins;
    let blocks_x = (cells_x - params.block_size) / params.block_stride + 1;
    let blocks_y = (cells_y - params.block_size) / params.block_stride + 1;
    let block_len = params.block_size * params.block_size * bins;
    let mut values = Vec::with_capacity(blocks_x * blocks_y * block_len);
    let mut block = vec![0.0_f32; block_len];

    for by in 0..blocks_y {
        let cy0 = by * params.block_stride;
        for bx in 0..blocks_x {
            let cx0 = bx * params.block_stride;
            let mut off = 0;
            let mut norm_sq = 0.0_f32;
            for dy in 0..params.block_size {
                for dx in 0..params.block_size {
                    let base = ((cy0 + dy) * cells_x + (cx0 + dx)) * bins;
                    let hist = &cell_hists[base..base + bins];
                    block[off..off + bins].copy_from_slice(hist);
                    for &v in hist {
                        norm_sq += v * v;
                    }
                    off += bins;
                }
            }

            let inv_norm1 = 1.0 / (norm_sq + EPS).sqrt();
            let mut norm_sq2 = 0.0_f32;
            for v in &mut block {
                let c = (*v * inv_norm1).min(params.l2_hys_clip);
                *v = c;
                norm_sq2 += c * c;
            }
            let inv_norm2 = 1.0 / (norm_sq2 + EPS).sqrt();
            for &v in &block {
                values.push(v * inv_norm2);
            }
        }
    }

    HogDescriptor {
        values,
        blocks_x,
        blocks_y,
        block_len,
    }
}
