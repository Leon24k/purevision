//! Gaussian image pyramids (Burt-Adelson 5-tap separable downsampling).

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::filter::clamp_index;

/// Downsamples `src` by a factor of 2 using a separable `[1, 4, 6, 4, 1] / 16` Gaussian filter.
pub fn pyr_down(src: ImageView<'_, Gray8>) -> Result<Image<Gray8>> {
    let sw = src.width();
    let sh = src.height();
    let dw = sw.div_ceil(2);
    let dh = sh.div_ceil(2);

    // Horizontal pass into `dw x sh` intermediate f32 buffer (only evaluating even columns)
    let mut temp = vec![0.0_f32; dw * sh];
    for y in 0..sh {
        let srow = src.row(y);
        let trow = &mut temp[y * dw..(y + 1) * dw];
        for (dx, out) in trow.iter_mut().enumerate().take(dw) {
            let cx = (dx * 2) as isize;
            let v0 = f32::from(srow[clamp_index(cx - 2, sw)]);
            let v1 = f32::from(srow[clamp_index(cx - 1, sw)]);
            let v2 = f32::from(srow[clamp_index(cx, sw)]);
            let v3 = f32::from(srow[clamp_index(cx + 1, sw)]);
            let v4 = f32::from(srow[clamp_index(cx + 2, sw)]);
            *out = (v0 + 4.0 * v1 + 6.0 * v2 + 4.0 * v3 + v4) * (1.0 / 16.0);
        }
    }

    // Vertical pass evaluating even rows
    let mut dst = Image::<Gray8>::new(dw, dh)?;
    for dy in 0..dh {
        let cy = (dy * 2) as isize;
        let y0 = clamp_index(cy - 2, sh);
        let y1 = clamp_index(cy - 1, sh);
        let y2 = clamp_index(cy, sh);
        let y3 = clamp_index(cy + 1, sh);
        let y4 = clamp_index(cy + 2, sh);

        let r0 = &temp[y0 * dw..(y0 + 1) * dw];
        let r1 = &temp[y1 * dw..(y1 + 1) * dw];
        let r2 = &temp[y2 * dw..(y2 + 1) * dw];
        let r3 = &temp[y3 * dw..(y3 + 1) * dw];
        let r4 = &temp[y4 * dw..(y4 + 1) * dw];

        let drow = dst.row_mut(dy);
        for dx in 0..dw {
            let v = (r0[dx] + 4.0 * r1[dx] + 6.0 * r2[dx] + 4.0 * r3[dx] + r4[dx]) * (1.0 / 16.0);
            drow[dx] = v.round().clamp(0.0, 255.0) as u8;
        }
    }

    Ok(dst)
}

/// Builds a multi-scale Gaussian pyramid with `levels` images (level 0 is a copy of `src`).
pub fn build_gaussian_pyramid(
    src: ImageView<'_, Gray8>,
    levels: usize,
) -> Result<Vec<Image<Gray8>>> {
    if levels == 0 {
        return Err(VisionError::InvalidParameter {
            name: "levels",
            reason: "must be at least 1",
        });
    }
    let mut pyramid = Vec::with_capacity(levels);
    pyramid.push(src.to_owned_image());

    for _ in 1..levels {
        let prev = pyramid.last().expect("pyramid non-empty");
        if prev.width() < 2 || prev.height() < 2 {
            break;
        }
        pyramid.push(pyr_down(prev.as_view())?);
    }

    Ok(pyramid)
}
