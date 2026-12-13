//! Fast color-space conversions supporting packed RGB/BGR/RGBA/BGRA and camera YUYV/NV12 formats.

#![allow(clippy::inline_always)] // helpers must be compiled for the dispatched CPU

use purevision_core::{
    Bgr8, Bgra8, Frame, Gray8, Image, ImageView, Pixel, PixelFormat, Result, Rgb8, Rgba8,
    VisionError,
};

use crate::rows::for_each_row;
use purevision_core::dispatch;

/// BT.601 fixed-point luma from a pixel whose red / blue channels sit at offsets `R` / `B`.
fn packed_to_gray_into<P, const R: usize, const B: usize>(
    src: ImageView<'_, P>,
    dst: &mut Image<Gray8>,
) -> Result<()>
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = (src.width(), src.height());
    dst.resize_or_alloc(width, height)?;
    let stride = dst.stride();
    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || (),
        |(), y, drow| {
            luma_row::<R, B>(&mut drow[..width], src.row(y), P::CHANNELS);
        },
    );
    Ok(())
}

/// One row of BT.601 luma. The weights sum to 256, so the sum fits u16 lanes.
fn luma_row<const R: usize, const B: usize>(dst: &mut [u8], src: &[u8], channels: usize) {
    // The channel count must be a compile-time constant for the loop to vectorize.
    #[inline(always)]
    fn luma<const CH: usize, const R: usize, const B: usize>(dst: &mut [u8], src: &[u8]) {
        for (d, px) in dst.iter_mut().zip(src.as_chunks::<CH>().0) {
            let (r, g, b) = (u16::from(px[R]), u16::from(px[1]), u16::from(px[B]));
            *d = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
        }
    }
    match channels {
        3 => dispatch(|| luma::<3, R, B>(dst, src)),
        _ => dispatch(|| luma::<4, R, B>(dst, src)),
    }
}

/// Converts an `Rgb8` view to grayscale using BT.601 fixed-point luma weights into `dst`.
pub fn rgb_to_gray_into(src: ImageView<'_, Rgb8>, dst: &mut Image<Gray8>) -> Result<()> {
    packed_to_gray_into::<_, 0, 2>(src, dst)
}

/// Allocates and converts an `Rgb8` view to `Image<Gray8>`.
pub fn rgb_to_gray(src: ImageView<'_, Rgb8>) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    rgb_to_gray_into(src, &mut dst)?;
    Ok(dst)
}

/// Converts a `Bgr8` view to grayscale into `dst`.
pub fn bgr_to_gray_into(src: ImageView<'_, Bgr8>, dst: &mut Image<Gray8>) -> Result<()> {
    packed_to_gray_into::<_, 2, 0>(src, dst)
}

/// Allocates and converts a `Bgr8` view to `Image<Gray8>`.
pub fn bgr_to_gray(src: ImageView<'_, Bgr8>) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    bgr_to_gray_into(src, &mut dst)?;
    Ok(dst)
}

/// Converts an `Rgba8` view to grayscale into `dst`.
pub fn rgba_to_gray_into(src: ImageView<'_, Rgba8>, dst: &mut Image<Gray8>) -> Result<()> {
    packed_to_gray_into::<_, 0, 2>(src, dst)
}

/// Allocates and converts a `Rgba8` view to `Image<Gray8>`.
pub fn rgba_to_gray(src: ImageView<'_, Rgba8>) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    rgba_to_gray_into(src, &mut dst)?;
    Ok(dst)
}

/// Converts a `Bgra8` view to grayscale into `dst`.
pub fn bgra_to_gray_into(src: ImageView<'_, Bgra8>, dst: &mut Image<Gray8>) -> Result<()> {
    packed_to_gray_into::<_, 2, 0>(src, dst)
}

/// Allocates and converts a `Bgra8` view to `Image<Gray8>`.
pub fn bgra_to_gray(src: ImageView<'_, Bgra8>) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    bgra_to_gray_into(src, &mut dst)?;
    Ok(dst)
}

/// Extracts luma (Y channel) directly from a runtime-typed [`Frame`] into `dst`.
///
/// Supports `Gray8`, `Rgb8`, `Bgr8`, `Rgba8`, `Bgra8`, `Yuyv`, and `Nv12`. For YUV formats the
/// Y plane is copied as-is (no range expansion), which is the cheapest path for camera frames.
pub fn frame_to_gray_into(frame: &Frame, dst: &mut Image<Gray8>) -> Result<()> {
    let (width, height) = (frame.width(), frame.height());
    match frame.format() {
        PixelFormat::Rgb8 => rgb_to_gray_into(frame.as_rgb_view()?, dst),
        PixelFormat::Bgr8 => bgr_to_gray_into(frame.as_bgr_view()?, dst),
        PixelFormat::Rgba8 => rgba_to_gray_into(frame.as_rgba_view()?, dst),
        PixelFormat::Bgra8 => bgra_to_gray_into(frame.as_bgra_view()?, dst),
        PixelFormat::Gray8 | PixelFormat::Nv12 | PixelFormat::Yuyv => {
            let yuyv = frame.format() == PixelFormat::Yuyv;
            let src_stride = frame.stride_bytes();
            let raw = frame.data();
            dst.resize_or_alloc(width, height)?;
            let stride = dst.stride();
            for_each_row(
                dst.as_raw_slice_mut(),
                stride,
                height,
                || (),
                |(), y, drow| {
                    let srow = &raw[y * src_stride..];
                    if yuyv {
                        // Packed [Y0, U, Y1, V]: luma sits at every even byte.
                        for (d, px) in drow[..width].iter_mut().zip(srow.as_chunks::<2>().0) {
                            *d = px[0];
                        }
                    } else {
                        drow[..width].copy_from_slice(&srow[..width]);
                    }
                },
            );
            Ok(())
        }
        other => Err(VisionError::UnsupportedFormat(other)),
    }
}

/// Allocates and converts any supported [`Frame`] into a grayscale [`Image<Gray8>`].
pub fn frame_to_gray(frame: &Frame) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(frame.width(), frame.height())?;
    frame_to_gray_into(frame, &mut dst)?;
    Ok(dst)
}

/// BT.601 limited-range ("TV range", the usual webcam YUYV/NV12 encoding) YUV to RGB.
#[inline]
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let c = 298 * (i32::from(y) - 16);
    let d = i32::from(u) - 128;
    let e = i32::from(v) - 128;
    let clamp = |x: i32| ((x + 128) >> 8).clamp(0, 255) as u8;
    [
        clamp(c + 409 * e),
        clamp(c - 100 * d - 208 * e),
        clamp(c + 516 * d),
    ]
}

/// Converts any supported [`Frame`] into packed `Rgb8` (for display, encoding, or color processing).
///
/// Supports `Gray8`, `Rgb8`, `Bgr8`, `Rgba8`, `Bgra8`, `Yuyv`, and `Nv12` (BT.601 limited range).
///
/// ```
/// use purevision_core::{Frame, Image, PixelFormat, Rgb8};
/// use purevision_imgproc::frame_to_rgb_into;
///
/// // 2x1 YUYV frame: one white and one black pixel.
/// let frame = Frame::new(vec![235, 128, 16, 128], 2, 1, 4, PixelFormat::Yuyv, 0, 0)?;
/// let mut rgb = Image::<Rgb8>::new(2, 1)?;
/// frame_to_rgb_into(&frame, &mut rgb)?;
/// assert_eq!(rgb.row(0), &[255, 255, 255, 0, 0, 0]);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn frame_to_rgb_into(frame: &Frame, dst: &mut Image<Rgb8>) -> Result<()> {
    let (width, height) = (frame.width(), frame.height());
    let format = frame.format();
    if !matches!(
        format,
        PixelFormat::Rgb8
            | PixelFormat::Gray8
            | PixelFormat::Bgr8
            | PixelFormat::Rgba8
            | PixelFormat::Bgra8
            | PixelFormat::Yuyv
            | PixelFormat::Nv12
    ) {
        return Err(VisionError::UnsupportedFormat(format));
    }
    let src_stride = frame.stride_bytes();
    let raw = frame.data();
    dst.resize_or_alloc(width, height)?;
    let stride = dst.stride();

    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        height,
        || (),
        |(), y, drow| {
            let drow = &mut drow[..width * 3];
            let srow = &raw[y * src_stride..];
            match format {
                PixelFormat::Rgb8 => drow.copy_from_slice(&srow[..width * 3]),
                PixelFormat::Gray8 => {
                    for (d, &g) in drow.as_chunks_mut::<3>().0.iter_mut().zip(&srow[..width]) {
                        d.fill(g);
                    }
                }
                PixelFormat::Bgr8 | PixelFormat::Rgba8 | PixelFormat::Bgra8 => {
                    let (n, swap) = match format {
                        PixelFormat::Bgr8 => (3, true),
                        PixelFormat::Rgba8 => (4, false),
                        _ => (4, true),
                    };
                    for (d, s) in drow
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(srow.chunks_exact(n))
                    {
                        *d = if swap {
                            [s[2], s[1], s[0]]
                        } else {
                            [s[0], s[1], s[2]]
                        };
                    }
                }
                PixelFormat::Yuyv => {
                    // Each 4-byte macropixel [Y0, U, Y1, V] covers 2 output pixels.
                    for (x, d) in drow.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let m = &srow[(x / 2) * 4..(x / 2) * 4 + 4];
                        let luma = if x % 2 == 0 { m[0] } else { m[2] };
                        *d = yuv_to_rgb(luma, m[1], m[3]);
                    }
                }
                PixelFormat::Nv12 => {
                    // Interleaved UV plane follows the Y plane, one UV row per two Y rows.
                    let uv = &raw[height * src_stride + (y / 2) * src_stride..];
                    for (x, d) in drow.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let c = (x / 2) * 2;
                        *d = yuv_to_rgb(srow[x], uv[c], uv[c + 1]);
                    }
                }
                _ => unreachable!("rejected above"),
            }
        },
    );
    Ok(())
}

/// Allocates and converts any supported [`Frame`] into an [`Image<Rgb8>`]. See [`frame_to_rgb_into`].
pub fn frame_to_rgb(frame: &Frame) -> Result<Image<Rgb8>> {
    let mut dst = Image::<Rgb8>::new(frame.width(), frame.height())?;
    frame_to_rgb_into(frame, &mut dst)?;
    Ok(dst)
}

/// Converts any supported [`Frame`] to semi-planar `Nv12` (BT.601 limited range, 2x2-averaged chroma).
///
/// The inverse of the camera path in [`frame_to_rgb_into`]; used by video writers. The row stride
/// is the width rounded up to even.
///
/// ```
/// use purevision_core::{Frame, PixelFormat};
/// use purevision_imgproc::{frame_to_nv12, frame_to_rgb};
///
/// let red = Frame::new(vec![255, 0, 0, 255, 0, 0], 2, 1, 6, PixelFormat::Rgb8, 0, 0)?;
/// let nv12 = frame_to_nv12(&red)?;
/// assert_eq!(nv12.format(), PixelFormat::Nv12);
/// let back = frame_to_rgb(&nv12)?;
/// assert!(back.row(0)[0] > 250 && back.row(0)[1] < 5);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn frame_to_nv12(frame: &Frame) -> Result<Frame> {
    if frame.format() == PixelFormat::Nv12 {
        return Ok(frame.clone());
    }
    let rgb = frame_to_rgb(frame)?;
    let (w, h) = (rgb.width(), rgb.height());
    let stride = w.div_ceil(2) * 2;
    let (cw, chh) = (w.div_ceil(2), h.div_ceil(2));
    let view = rgb.as_view();
    let mut data = vec![128_u8; stride * h + stride * chh];
    let (luma, chroma) = data.split_at_mut(stride * h);

    for (y, lrow) in luma.chunks_mut(stride).enumerate() {
        for (l, p) in lrow.iter_mut().zip(view.row(y).as_chunks::<3>().0) {
            let (r, g, b) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
            *l = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
        }
    }
    for (cy, crow) in chroma.chunks_mut(stride).enumerate() {
        let (y0, y1) = (cy * 2, (cy * 2 + 1).min(h - 1));
        for cx in 0..cw {
            let (x0, x1) = (cx * 2, (cx * 2 + 1).min(w - 1));
            let mut sum = [0_i32; 3];
            for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                for (s, &v) in sum.iter_mut().zip(view.pixel(x, y)) {
                    *s += i32::from(v);
                }
            }
            let [r, g, b] = sum.map(|v| (v + 2) / 4);
            crow[cx * 2] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128) as u8;
            crow[cx * 2 + 1] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128) as u8;
        }
    }
    Frame::new(
        data,
        w,
        h,
        stride,
        PixelFormat::Nv12,
        frame.timestamp_ns(),
        frame.sequence(),
    )
}
