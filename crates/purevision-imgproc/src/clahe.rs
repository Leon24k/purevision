//! Contrast Limited Adaptive Histogram Equalization (`CLAHE`, Zuiderveld 1994).
//!
//! Enhances local contrast in low-light or unevenly illuminated frames without blowing up sensor
//! noise, matching the tile-clip-and-interpolate algorithm of `cv2.createCLAHE`.

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::rows::for_each_row;

/// Configuration for [`clahe_into`] and [`clahe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaheParams {
    /// Contrast amplification limit as a multiple of the uniform bin average (`2.0..=4.0` typical;
    /// `0.0` disables clipping).
    pub clip_limit: f32,
    /// Number of horizontal tiles (typically `8`).
    pub tile_grid_x: usize,
    /// Number of vertical tiles (typically `8`).
    pub tile_grid_y: usize,
}

impl Default for ClaheParams {
    fn default() -> Self {
        Self {
            clip_limit: 2.0,
            tile_grid_x: 8,
            tile_grid_y: 8,
        }
    }
}

/// Applies CLAHE to `src` and writes the enhanced grayscale image into `dst`.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_imgproc::{ClaheParams, clahe_into};
///
/// let mut src = Image::<Gray8>::new(64, 64)?;
/// for y in 0..64 {
///     for x in 0..64 {
///         src.row_mut(y)[x] = 40 + ((x + y) % 16) as u8; // low-contrast input
///     }
/// }
/// let mut dst = Image::<Gray8>::new(1, 1)?;
/// clahe_into(src.as_view(), &mut dst, ClaheParams::default())?;
/// let min = *dst.as_raw_slice().iter().min().unwrap();
/// let max = *dst.as_raw_slice().iter().max().unwrap();
/// assert!(max - min > 50, "contrast expanded: {min}..={max}");
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn clahe_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Image<Gray8>,
    params: ClaheParams,
) -> Result<()> {
    if !params.clip_limit.is_finite() || params.clip_limit < 0.0 {
        return Err(VisionError::InvalidParameter {
            name: "clip_limit",
            reason: "must be finite and >= 0.0",
        });
    }
    if params.tile_grid_x == 0 || params.tile_grid_y == 0 {
        return Err(VisionError::InvalidParameter {
            name: "tile_grid",
            reason: "tile_grid_x and tile_grid_y must be >= 1",
        });
    }

    let (w, h) = (src.width(), src.height());
    dst.resize_or_alloc(w, h)?;

    let gx = params.tile_grid_x.min(w);
    let gy = params.tile_grid_y.min(h);

    // Tile bounds `[x_edges[tx] .. x_edges[tx + 1]]` covering the entire image with no gaps.
    let x_edges: Vec<usize> = (0..=gx).map(|i| i * w / gx).collect();
    let y_edges: Vec<usize> = (0..=gy).map(|i| i * h / gy).collect();

    // 1. Build per-tile clipped & redistributed CDF lookup tables.
    let luts = build_all_tile_luts(src, &x_edges, &y_edges, gx, gy, params.clip_limit);

    // Precompute tile centers and horizontal interpolation weights for every column.
    let x_centers: Vec<f32> = (0..gx)
        .map(|tx| f32::midpoint(x_edges[tx] as f32, x_edges[tx + 1] as f32) - 0.5)
        .collect();
    let y_centers: Vec<f32> = (0..gy)
        .map(|ty| f32::midpoint(y_edges[ty] as f32, y_edges[ty + 1] as f32) - 0.5)
        .collect();

    let x_interp: Vec<(usize, usize, u32)> =
        (0..w).map(|x| tile_interp(x as f32, &x_centers)).collect();
    let y_interp: Vec<(usize, usize, u32)> =
        (0..h).map(|y| tile_interp(y as f32, &y_centers)).collect();

    // 2. Bilinearly interpolate tile LUTs per pixel in Q11 fixed point across parallel row bands.
    let stride = dst.stride();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        h,
        || (),
        |(), y, drow| {
            let (ty0, ty1, wy) = y_interp[y];
            let inv_wy = ONE - wy;
            let row_t0 = ty0 * gx;
            let row_t1 = ty1 * gx;
            let srow = src.row(y);
            for ((out, &px), &(tx0, tx1, wx)) in drow[..w].iter_mut().zip(srow).zip(&x_interp) {
                let inv_wx = ONE - wx;
                let idx = usize::from(px);
                let v00 = u32::from(luts[row_t0 + tx0][idx]);
                let v10 = u32::from(luts[row_t0 + tx1][idx]);
                let v01 = u32::from(luts[row_t1 + tx0][idx]);
                let v11 = u32::from(luts[row_t1 + tx1][idx]);
                let top = v00 * inv_wx + v10 * wx;
                let bot = v01 * inv_wx + v11 * wx;
                *out = ((top * inv_wy + bot * wy + (1 << 21)) >> 22) as u8;
            }
        },
    );

    Ok(())
}

/// Allocates and applies CLAHE to `src`. See [`clahe_into`].
pub fn clahe(src: ImageView<'_, Gray8>, params: ClaheParams) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    clahe_into(src, &mut dst, params)?;
    Ok(dst)
}

const ONE: u32 = 1 << 11;

fn build_all_tile_luts(
    src: ImageView<'_, Gray8>,
    x_edges: &[usize],
    y_edges: &[usize],
    gx: usize,
    gy: usize,
    clip_limit: f32,
) -> Vec<[u8; 256]> {
    let mut luts = vec![[0_u8; 256]; gx * gy];
    #[cfg(feature = "parallel")]
    if src.width() * src.height() >= 65_536 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        luts.par_iter_mut().enumerate().for_each(|(idx, lut)| {
            let (ty, tx) = (idx / gx, idx % gx);
            build_tile_lut(
                src,
                x_edges[tx],
                x_edges[tx + 1],
                y_edges[ty],
                y_edges[ty + 1],
                clip_limit,
                lut,
            );
        });
        return luts;
    }

    for ty in 0..gy {
        for tx in 0..gx {
            build_tile_lut(
                src,
                x_edges[tx],
                x_edges[tx + 1],
                y_edges[ty],
                y_edges[ty + 1],
                clip_limit,
                &mut luts[ty * gx + tx],
            );
        }
    }
    luts
}

fn build_tile_lut(
    src: ImageView<'_, Gray8>,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    clip_limit: f32,
    lut: &mut [u8; 256],
) {
    let mut hist = [0_u32; 256];
    let area = ((x1 - x0) * (y1 - y0)) as u32;
    for y in y0..y1 {
        for &v in &src.row(y)[x0..x1] {
            hist[usize::from(v)] += 1;
        }
    }

    if clip_limit > 0.0 && area > 0 {
        let limit = ((f64::from(clip_limit) * f64::from(area) / 256.0).round() as u32).max(1);
        let mut excess = 0_u32;
        for bin in &mut hist {
            if *bin > limit {
                excess += *bin - limit;
                *bin = limit;
            }
        }
        let avg_inc = excess / 256;
        let mut rem = excess % 256;
        for bin in &mut hist {
            *bin += avg_inc;
        }
        if rem > 0 {
            let step = (256 / rem as usize).max(1);
            let mut idx = 0;
            while rem > 0 {
                hist[idx] += 1;
                rem -= 1;
                idx = (idx + step) & 255;
            }
        }
    }

    if area > 0 {
        let scale = 255.0 / f64::from(area);
        let mut cdf = 0_u32;
        for (i, &count) in hist.iter().enumerate() {
            cdf += count;
            lut[i] = (f64::from(cdf) * scale).round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn tile_interp(pos: f32, centers: &[f32]) -> (usize, usize, u32) {
    let n = centers.len();
    if n <= 1 || pos <= centers[0] {
        return (0, 0, 0);
    }
    if pos >= centers[n - 1] {
        return (n - 1, n - 1, 0);
    }
    let mut i0 = 0;
    while i0 + 1 < n && centers[i0 + 1] < pos {
        i0 += 1;
    }
    let i1 = i0 + 1;
    let span = (centers[i1] - centers[i0]).max(1e-6);
    let w = (((pos - centers[i0]) / span) * ONE as f32 + 0.5) as u32;
    (i0, i1, w.min(ONE))
}
