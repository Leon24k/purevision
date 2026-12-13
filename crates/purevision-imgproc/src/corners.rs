//! Corner-strength maps (minimum eigenvalue of the gradient structure tensor).

use purevision_core::{Gray8, GrayF32, Image, ImageView, Result, dispatch};

use crate::filter::{sobel_row, sobel_rows};
use crate::rows::for_each_band;

/// Writes the Shi-Tomasi corner strength of every pixel into `dst` (resized as needed): the
/// smaller eigenvalue of the 3x3-Sobel structure tensor summed over a
/// `(2 * block_radius + 1)^2` window. Pixels within `block_radius` of the border, and pixels
/// with a non-positive eigenvalue, are `0`.
///
/// ```
/// use purevision_core::{Gray8, GrayF32, Image};
/// use purevision_imgproc::corner_min_eigen_val_into;
///
/// let mut img = Image::<Gray8>::new(32, 32)?;
/// for y in 16..32 {
///     img.row_mut(y)[16..].fill(255); // one corner at (16, 16)
/// }
/// let mut strength = Image::<GrayF32>::new(1, 1)?;
/// corner_min_eigen_val_into(img.as_view(), 1, &mut strength)?;
/// assert!(strength.row(16)[16] > 0.0);
/// assert_eq!(strength.row(16)[4], 0.0); // straight edge: one gradient direction only
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn corner_min_eigen_val_into(
    src: ImageView<'_, Gray8>,
    block_radius: usize,
    dst: &mut Image<GrayF32>,
) -> Result<()> {
    let (w, h) = (src.width(), src.height());
    let r = block_radius;
    dst.resize_or_alloc(w, h)?;
    let stride = dst.stride();
    if w <= 2 * r || h <= 2 * r {
        dst.as_raw_slice_mut().fill(0.0);
        return Ok(());
    }

    // Per band: horizontal window sums of the gradient products for the band's rows (plus `r`
    // above and below) go into a small scratch buffer, then rows are summed vertically.
    for_each_band(
        dst.as_raw_slice_mut(),
        stride,
        h,
        || Scratch::new(w),
        |s, y0, rows| {
            let y1 = y0 + rows.len().div_ceil(stride);
            let (lo, hi) = (y0.saturating_sub(r), (y1 + r).min(h));
            for t in &mut s.sums {
                t.resize((hi - lo) * w, 0.0);
            }
            for sy in lo..hi {
                let (top, mid, bot) = sobel_rows(src, sy);
                sobel_row(top, mid, bot, &mut s.gx, false);
                sobel_row(top, mid, bot, &mut s.gy, true);
                products(&s.gx, &s.gy, &mut s.prod);
                let at = (sy - lo) * w;
                for (sum, prod) in s.sums.iter_mut().zip(&s.prod) {
                    window_sum(&mut sum[at..at + w], prod, r);
                }
            }
            for (y, drow) in (y0..y1).zip(rows.chunks_mut(stride)) {
                let drow = &mut drow[..w];
                if y < r || y >= h - r {
                    drow.fill(0.0);
                    continue;
                }
                for (acc, sum) in s.acc.iter_mut().zip(&s.sums) {
                    let row = |sy: usize| &sum[(sy - lo) * w..(sy - lo + 1) * w];
                    acc.copy_from_slice(row(y - r));
                    for sy in y - r + 1..=y + r {
                        add(acc, row(sy));
                    }
                }
                min_eigen(drow, &s.acc);
                drow[..r].fill(0.0);
                drow[w - r..].fill(0.0);
            }
        },
    );
    Ok(())
}

/// Allocates and computes the corner strength map. See [`corner_min_eigen_val_into`].
pub fn corner_min_eigen_val(
    src: ImageView<'_, Gray8>,
    block_radius: usize,
) -> Result<Image<GrayF32>> {
    let mut dst = Image::<GrayF32>::new(src.width(), src.height())?;
    corner_min_eigen_val_into(src, block_radius, &mut dst)?;
    Ok(dst)
}

/// Per-worker buffers; the three-element arrays hold `Ix*Ix`, `Iy*Iy`, `Ix*Iy`.
struct Scratch {
    gx: Vec<i16>,
    gy: Vec<i16>,
    prod: [Vec<f32>; 3],
    sums: [Vec<f32>; 3],
    acc: [Vec<f32>; 3],
}

impl Scratch {
    fn new(w: usize) -> Self {
        let row = || vec![0.0_f32; w];
        Self {
            gx: vec![0; w],
            gy: vec![0; w],
            prod: [row(), row(), row()],
            sums: [Vec::new(), Vec::new(), Vec::new()],
            acc: [row(), row(), row()],
        }
    }
}

fn products(gx: &[i16], gy: &[i16], [xx, yy, xy]: &mut [Vec<f32>; 3]) {
    dispatch(|| {
        let out = xx.iter_mut().zip(yy.iter_mut()).zip(xy.iter_mut());
        for (((xx, yy), xy), (&gx, &gy)) in out.zip(gx.iter().zip(gy)) {
            let (gx, gy) = (i32::from(gx), i32::from(gy));
            *xx = (gx * gx) as f32;
            *yy = (gy * gy) as f32;
            *xy = (gx * gy) as f32;
        }
    });
}

/// `out[x] = sum(p[x - r..=x + r])` for `x` in `r..w - r` (the rest is left untouched).
fn window_sum(out: &mut [f32], p: &[f32], r: usize) {
    let n = p.len() - 2 * r;
    let out = &mut out[r..r + n];
    out.copy_from_slice(&p[..n]);
    for k in 1..=2 * r {
        add(out, &p[k..k + n]);
    }
}

fn add(acc: &mut [f32], other: &[f32]) {
    dispatch(|| {
        for (a, &o) in acc.iter_mut().zip(other) {
            *a += o;
        }
    });
}

/// Smaller eigenvalue of `[[xx, xy], [xy, yy]]`, clamped at zero.
fn min_eigen(out: &mut [f32], [xx, yy, xy]: &[Vec<f32>; 3]) {
    dispatch(|| {
        for (o, ((&xx, &yy), &xy)) in out.iter_mut().zip(xx.iter().zip(yy).zip(xy)) {
            let diff = xx - yy;
            let disc = (diff * diff + 4.0 * xy * xy).sqrt();
            *o = (0.5 * (xx + yy - disc)).max(0.0);
        }
    });
}
