//! Gaussian image pyramids (Burt-Adelson 5-tap separable downsampling).

use purevision_core::{Gray8, Image, ImageView, Result, VisionError};

use crate::filter::clamp_index;
use crate::rows::for_each_row;
use purevision_core::dispatch;

/// Downsamples `src` by a factor of 2 into `dst` using a separable `[1, 4, 6, 4, 1] / 16` Gaussian filter.
///
/// `dst` is resized to `ceil(w / 2) x ceil(h / 2)`, reusing its allocation when possible.
pub fn pyr_down_into(src: ImageView<'_, Gray8>, dst: &mut Image<Gray8>) -> Result<()> {
    let sw = src.width();
    let sh = src.height();
    let dw = sw.div_ceil(2);
    let dh = sh.div_ceil(2);

    // Per output row: vertical 5-tap over full-width source rows into a u16 row padded by two
    // replicated samples per side, split into even / odd samples, then the horizontal 5-tap as
    // plain element-wise loops. Integer weights: the vertical sum is at most 16 * 255 and the
    // horizontal one 256 * 255, so everything fits 16-bit lanes.
    dst.resize_or_alloc(dw, dh)?;
    let stride = dst.stride();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        dh,
        || {
            (
                vec![0_u16; 2 * (dw + 2)],
                vec![0_u16; dw + 2],
                vec![0_u16; dw + 2],
            )
        },
        |(tmp, even, odd), dy, drow| {
            let cy = (dy * 2) as isize;
            let r = |o: isize| src.row(clamp_index(cy + o, sh));
            vertical_5tap(&mut tmp[2..2 + sw], [r(-2), r(-1), r(0), r(1), r(2)]);
            let (first, last) = (tmp[2], tmp[sw + 1]);
            tmp[..2].fill(first);
            tmp[sw + 2..].fill(last);
            horizontal_5tap_decimate(&mut drow[..dw], tmp, even, odd);
        },
    );
    Ok(())
}

/// `out[x] = r0[x] + 4 * (r1[x] + r3[x]) + 6 * r2[x] + r4[x]`.
fn vertical_5tap(out: &mut [u16], [r0, r1, r2, r3, r4]: [&[u8]; 5]) {
    dispatch(|| {
        let rows = r0.iter().zip(r1).zip(r2).zip(r3).zip(r4);
        for (t, ((((&a, &b), &c), &d), &e)) in out.iter_mut().zip(rows) {
            let [a, b, c, d, e] = [a, b, c, d, e].map(u16::from);
            *t = a + 4 * (b + d) + 6 * c + e;
        }
    });
}

/// 5-tap filter of `padded` (two extra samples per side) sampled at every second position.
fn horizontal_5tap_decimate(out: &mut [u8], padded: &[u16], even: &mut [u16], odd: &mut [u16]) {
    dispatch(|| {
        for ((p, e), o) in padded
            .as_chunks::<2>()
            .0
            .iter()
            .zip(even.iter_mut())
            .zip(odd.iter_mut())
        {
            *e = p[0];
            *o = p[1];
        }
        // Output `i` is centered on `even[i + 1]`.
        let n = out.len();
        let taps = even[..n]
            .iter()
            .zip(&odd[..n])
            .zip(&even[1..=n])
            .zip(&odd[1..=n])
            .zip(&even[2..n + 2]);
        for (d, ((((&a, &b), &c), &e), &f)) in out.iter_mut().zip(taps) {
            *d = ((a + 4 * (b + e) + 6 * c + f + 128) >> 8) as u8;
        }
    });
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
