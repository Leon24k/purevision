//! Pixel format tags and compile-time pixel marker types.

/// Runtime pixel layout descriptor used by [`crate::Frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// 8-bit single-channel grayscale.
    Gray8,
    /// 24-bit packed RGB (`[R, G, B]`).
    Rgb8,
    /// 24-bit packed BGR (`[B, G, R]`).
    Bgr8,
    /// 32-bit packed RGBA (`[R, G, B, A]`).
    Rgba8,
    /// 32-bit packed BGRA (`[B, G, R, A]`, common on macOS `AVFoundation` & Windows).
    Bgra8,
    /// Packed YUV 4:2:2 (`[Y0, U, Y1, V]` — 2 bytes per pixel on average, common on V4L2/MSMF webcams).
    Yuyv,
    /// Semi-planar YUV 4:2:0 (`Y` plane followed by interleaved `UV` plane).
    Nv12,
    /// 32-bit floating-point single-channel grayscale (typically normalized `[0.0, 1.0]`).
    GrayF32,
}

impl PixelFormat {
    /// Minimum bytes required for a single row of `width` pixels in packed formats.
    ///
    /// For semi-planar [`PixelFormat::Nv12`], returns the Y-plane row width in bytes. Chroma-subsampled
    /// formats (`Yuyv`, `Nv12`) round odd widths up to a whole 2-pixel chroma pair.
    #[inline]
    pub const fn min_row_bytes(self, width: usize) -> Option<usize> {
        let (width, factor) = match self {
            Self::Gray8 => (width, 1),
            Self::Nv12 => (width.div_ceil(2) * 2, 1),
            Self::Yuyv => (width.div_ceil(2) * 2, 2),
            Self::Rgb8 | Self::Bgr8 => (width, 3),
            Self::Rgba8 | Self::Bgra8 | Self::GrayF32 => (width, 4),
        };
        width.checked_mul(factor)
    }

    /// Minimum total byte size for a frame of `width` x `height` with the given row `stride_bytes`.
    #[inline]
    pub const fn min_buffer_bytes(self, height: usize, stride_bytes: usize) -> Option<usize> {
        match self {
            Self::Nv12 => {
                // Y plane (height * stride) + UV plane (ceil(height / 2) * stride)
                let Some(y_bytes) = height.checked_mul(stride_bytes) else {
                    return None;
                };
                let uv_rows = height.div_ceil(2);
                let Some(uv_bytes) = uv_rows.checked_mul(stride_bytes) else {
                    return None;
                };
                y_bytes.checked_add(uv_bytes)
            }
            _ => height.checked_mul(stride_bytes),
        }
    }
}

/// Compile-time pixel type marker used by [`crate::Image`], [`crate::ImageView`], and [`crate::ImageViewMut`].
pub trait Pixel: Copy + Default + Send + Sync + 'static {
    /// Underlying channel storage primitive (`u8` or `f32`).
    type Subpixel: Copy + Default + Send + Sync + 'static;

    /// Number of channels per pixel.
    const CHANNELS: usize;

    /// Corresponding runtime [`PixelFormat`].
    const FORMAT: PixelFormat;
}

/// 8-bit single-channel grayscale pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gray8;

impl Pixel for Gray8 {
    type Subpixel = u8;
    const CHANNELS: usize = 1;
    const FORMAT: PixelFormat = PixelFormat::Gray8;
}

/// 8-bit 3-channel RGB pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rgb8;

impl Pixel for Rgb8 {
    type Subpixel = u8;
    const CHANNELS: usize = 3;
    const FORMAT: PixelFormat = PixelFormat::Rgb8;
}

/// 8-bit 3-channel BGR pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bgr8;

impl Pixel for Bgr8 {
    type Subpixel = u8;
    const CHANNELS: usize = 3;
    const FORMAT: PixelFormat = PixelFormat::Bgr8;
}

/// 8-bit 4-channel RGBA pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rgba8;

impl Pixel for Rgba8 {
    type Subpixel = u8;
    const CHANNELS: usize = 4;
    const FORMAT: PixelFormat = PixelFormat::Rgba8;
}

/// 8-bit 4-channel BGRA pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bgra8;

impl Pixel for Bgra8 {
    type Subpixel = u8;
    const CHANNELS: usize = 4;
    const FORMAT: PixelFormat = PixelFormat::Bgra8;
}

/// 32-bit floating-point single-channel grayscale pixel.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GrayF32;

impl Pixel for GrayF32 {
    type Subpixel = f32;
    const CHANNELS: usize = 1;
    const FORMAT: PixelFormat = PixelFormat::GrayF32;
}
