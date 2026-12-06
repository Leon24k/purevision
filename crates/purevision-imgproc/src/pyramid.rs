//! Gaussian image pyramids (Burt-Adelson 5-tap separable downsampling).

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::filter::clamp_index;
use crate::rows::for_each_row;

/// Downsamples `src` by a factor of 2 into `dst` using a separable `[1, 4, 6, 4, 1] / 16` Gaussian filter.
///
/// `dst` is resized to `ceil(w / 2) x ceil(h / 2)`, reusing its allocation when possible.
pub fn pyr_down_into(src: ImageView<'_, Gray8>, dst: &mut Image<Gray8>) -> Result<()> {
    let sw = src.width();
    let sh = src.height();
    let dw = sw.div_ceil(2);
    let dh = sh.div_ceil(2);

    // Per output row: vertical 5-tap over full-width source rows (contiguous, vectorizes) into a
    // u16 scratch row, then the horizontal 5-tap at even columns. Integer weights: the vertical sum
    // is at most 16 * 255 and the horizontal one 256 * 255, so everything fits 16-bit lanes.
    dst.resize_or_alloc(dw, dh)?;
    let stride = dst.stride();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        dh,
        || vec![0_u16; sw],
        |tmp, dy, drow| {
            let cy = (dy * 2) as isize;
            let r = |o: isize| src.row(clamp_index(cy + o, sh));
            let (r0, r1, r2, r3, r4) = (r(-2), r(-1), r(0), r(1), r(2));
            for (x, t) in tmp.iter_mut().enumerate() {
                let [a, b, c, d, e] = [r0[x], r1[x], r2[x], r3[x], r4[x]].map(u16::from);
                *t = a + 4 * (b + d) + 6 * c + e;
            }
            let at = |x: isize| u32::from(tmp[clamp_index(x, sw)]);
            // Interior outputs (cx - 2 >= 0 and cx + 2 < sw) index directly.
            let interior = if sw >= 5 { (sw - 3) / 2 } else { 0 };
            for (dx, d) in drow[..dw].iter_mut().enumerate() {
                let cx = dx * 2;
                let v = if dx >= 1 && dx <= interior {
                    let t = &tmp[cx - 2..cx + 3];
                    u32::from(t[0] + 4 * (t[1] + t[3]) + 6 * t[2] + t[4])
                } else {
                    let c = cx as isize;
                    at(c - 2) + 4 * (at(c - 1) + at(c + 1)) + 6 * at(c) + at(c + 2)
                };
                *d = ((v + 128) >> 8) as u8;
            }
        },
    );
    Ok(())
}

/// Allocates and downsamples `src` by a factor of 2. See [`pyr_down_into`].
pub fn pyr_down(src: ImageView<'_, Gray8>) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(1, 1)?;
    pyr_down_into(src, &mut dst)?;
    Ok(dst)
}

/// Builds a Gaussian pyramid with up to `levels` images into `pyramid` (level 0 is a copy of `src`),
/// reusing the existing level allocations. Stops early once a level would be smaller than 2x2.
///
/// Keep the `Vec` alive across frames in real-time loops to make pyramid construction allocation-free.
pub fn build_gaussian_pyramid_into(
    src: ImageView<'_, Gray8>,
    levels: usize,
    pyramid: &mut Vec<Image<Gray8>>,
) -> Result<()> {
    if levels == 0 {
        return Err(VisionError::InvalidParameter {
            name: "levels",
            reason: "must be at least 1",
        });
    }
    if pyramid.is_empty() {
        pyramid.push(Image::new(1, 1)?);
    }
    let base = &mut pyramid[0];
    base.resize_or_alloc(src.width(), src.height())?;
    for y in 0..src.height() {
        base.row_mut(y).copy_from_slice(src.row(y));
    }

    let mut built = 1;
    while built < levels {
        let prev = &pyramid[built - 1];
        if prev.width() < 2 || prev.height() < 2 {
            break;
        }
        if pyramid.len() == built {
            pyramid.push(Image::new(1, 1)?);
        }
        let (done, rest) = pyramid.split_at_mut(built);
        pyr_down_into(done[built - 1].as_view(), &mut rest[0])?;
        built += 1;
    }
    pyramid.truncate(built);
    Ok(())
}

/// Builds a multi-scale Gaussian pyramid with `levels` images (level 0 is a copy of `src`).
pub fn build_gaussian_pyramid(
    src: ImageView<'_, Gray8>,
    levels: usize,
) -> Result<Vec<Image<Gray8>>> {
    let mut pyramid = Vec::with_capacity(levels);
    build_gaussian_pyramid_into(src, levels, &mut pyramid)?;
    Ok(pyramid)
}
