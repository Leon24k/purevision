//! Fast color-space conversions supporting packed RGB/BGR/RGBA/BGRA and camera YUYV/NV12 formats.

use purevision_core::{
    Bgr8, Bgra8, Frame, Gray8, Image, ImageView, PixelFormat, Result, Rgb8, Rgba8, VisionError,
};

/// Converts an `Rgb8` view to grayscale using BT.601 fixed-point luma weights into `dst`.
pub fn rgb_to_gray_into(src: ImageView<'_, Rgb8>, dst: &mut Image<Gray8>) -> Result<()> {
    dst.resize_or_alloc(src.width(), src.height())?;
    let width = src.width();
    let height = src.height();

    for y in 0..height {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        for (x, d) in drow.iter_mut().enumerate().take(width) {
            let base = x * 3;
            let r = u32::from(srow[base]);
            let g = u32::from(srow[base + 1]);
            let b = u32::from(srow[base + 2]);
            *d = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
        }
    }
    Ok(())
}

/// Allocates and converts an `Rgb8` view to `Image<Gray8>`.
pub fn rgb_to_gray(src: ImageView<'_, Rgb8>) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(src.width(), src.height())?;
    rgb_to_gray_into(src, &mut dst)?;
    Ok(dst)
}

/// Converts a `Bgr8` view to grayscale into `dst`.
pub fn bgr_to_gray_into(src: ImageView<'_, Bgr8>, dst: &mut Image<Gray8>) -> Result<()> {
    dst.resize_or_alloc(src.width(), src.height())?;
    let width = src.width();
    let height = src.height();

    for y in 0..height {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        for (x, d) in drow.iter_mut().enumerate().take(width) {
            let base = x * 3;
            let b = u32::from(srow[base]);
            let g = u32::from(srow[base + 1]);
            let r = u32::from(srow[base + 2]);
            *d = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
        }
    }
    Ok(())
}

/// Converts an `Rgba8` view to grayscale into `dst`.
pub fn rgba_to_gray_into(src: ImageView<'_, Rgba8>, dst: &mut Image<Gray8>) -> Result<()> {
    dst.resize_or_alloc(src.width(), src.height())?;
    let width = src.width();
    let height = src.height();

    for y in 0..height {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        for (x, d) in drow.iter_mut().enumerate().take(width) {
            let base = x * 4;
            let r = u32::from(srow[base]);
            let g = u32::from(srow[base + 1]);
            let b = u32::from(srow[base + 2]);
            *d = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
        }
    }
    Ok(())
}

/// Converts a `Bgra8` view to grayscale into `dst`.
pub fn bgra_to_gray_into(src: ImageView<'_, Bgra8>, dst: &mut Image<Gray8>) -> Result<()> {
    dst.resize_or_alloc(src.width(), src.height())?;
    let width = src.width();
    let height = src.height();

    for y in 0..height {
        let srow = src.row(y);
        let drow = dst.row_mut(y);
        for (x, d) in drow.iter_mut().enumerate().take(width) {
            let base = x * 4;
            let b = u32::from(srow[base]);
            let g = u32::from(srow[base + 1]);
            let r = u32::from(srow[base + 2]);
            *d = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
        }
    }
    Ok(())
}

/// Extracts luma (Y channel) directly from a runtime-typed [`Frame`] into `dst`.
///
/// Supports `Gray8`, `Rgb8`, `Bgr8`, `Rgba8`, `Bgra8`, `Yuyv`, and `Nv12`.
pub fn frame_to_gray_into(frame: &Frame, dst: &mut Image<Gray8>) -> Result<()> {
    let width = frame.width();
    let height = frame.height();

    match frame.format() {
        PixelFormat::Gray8 => {
            let view = frame.as_gray_view()?;
            dst.resize_or_alloc(width, height)?;
            for y in 0..height {
                dst.row_mut(y).copy_from_slice(view.row(y));
            }
            Ok(())
        }
        PixelFormat::Rgb8 => rgb_to_gray_into(frame.as_rgb_view()?, dst),
        PixelFormat::Bgr8 => bgr_to_gray_into(frame.as_bgr_view()?, dst),
        PixelFormat::Rgba8 => rgba_to_gray_into(frame.as_rgba_view()?, dst),
        PixelFormat::Bgra8 => bgra_to_gray_into(frame.as_bgra_view()?, dst),
        PixelFormat::Yuyv => {
            // Packed [Y0, U, Y1, V]: luma sits at every even byte index.
            dst.resize_or_alloc(width, height)?;
            let stride = frame.stride_bytes();
            let raw = frame.data();
            for y in 0..height {
                let srow = &raw[y * stride..y * stride + width * 2];
                let drow = dst.row_mut(y);
                for (x, d) in drow.iter_mut().enumerate().take(width) {
                    *d = srow[x * 2];
                }
            }
            Ok(())
        }
        PixelFormat::Nv12 => {
            // Semi-planar Y followed by UV: Y plane is directly the first height*stride bytes.
            dst.resize_or_alloc(width, height)?;
            let stride = frame.stride_bytes();
            let raw = frame.data();
            for y in 0..height {
                let srow = &raw[y * stride..y * stride + width];
                dst.row_mut(y).copy_from_slice(srow);
            }
            Ok(())
        }
        other @ PixelFormat::GrayF32 => Err(VisionError::UnsupportedFormat(other)),
    }
}

/// Allocates and converts any supported [`Frame`] into a grayscale [`Image<Gray8>`].
pub fn frame_to_gray(frame: &Frame) -> Result<Image<Gray8>> {
    let mut dst = Image::<Gray8>::new(frame.width(), frame.height())?;
    frame_to_gray_into(frame, &mut dst)?;
    Ok(dst)
}
