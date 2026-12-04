//! Runtime-typed video/camera [`Frame`] carrying format, stride, timestamp, and sequence metadata.

use crate::{
    Bgr8, Bgra8, Gray8, Image, ImageView, Pixel, PixelFormat, Result, Rgb8, Rgba8, Size,
    VisionError,
};

/// A captured camera or video frame with runtime pixel format and timing metadata.
#[derive(Debug, Clone)]
pub struct Frame {
    data: Vec<u8>,
    width: usize,
    height: usize,
    stride_bytes: usize,
    format: PixelFormat,
    timestamp_ns: u64,
    sequence: u64,
}

impl Frame {
    /// Creates a new validated `Frame`.
    pub fn new(
        data: Vec<u8>,
        width: usize,
        height: usize,
        stride_bytes: usize,
        format: PixelFormat,
        timestamp_ns: u64,
        sequence: u64,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let min_stride = format
            .min_row_bytes(width)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        if stride_bytes < min_stride {
            return Err(VisionError::InvalidStride {
                stride: stride_bytes,
                min_stride,
            });
        }
        let expected = format
            .min_buffer_bytes(height, stride_bytes)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        if data.len() < expected {
            return Err(VisionError::BufferTooSmall {
                actual: data.len(),
                expected,
            });
        }
        Ok(Self {
            data,
            width,
            height,
            stride_bytes,
            format,
            timestamp_ns,
            sequence,
        })
    }

    /// Creates a tightly packed `Frame` from an owned 8-bit [`Image<P>`].
    pub fn from_u8_image<P>(image: Image<P>, timestamp_ns: u64, sequence: u64) -> Self
    where
        P: Pixel<Subpixel = u8>,
    {
        let width = image.width();
        let height = image.height();
        let stride_bytes = image.stride();
        Self {
            data: image.into_vec(),
            width,
            height,
            stride_bytes,
            format: P::FORMAT,
            timestamp_ns,
            sequence,
        }
    }

    /// Frame width in pixels.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Frame height in pixels.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Frame dimensions as [`Size`].
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    /// Row stride in bytes.
    #[inline]
    pub const fn stride_bytes(&self) -> usize {
        self.stride_bytes
    }

    /// Runtime pixel format.
    #[inline]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    /// Capture timestamp in nanoseconds (monotonic or media clock).
    #[inline]
    pub const fn timestamp_ns(&self) -> u64 {
        self.timestamp_ns
    }

    /// Monotonically increasing frame sequence counter.
    #[inline]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Raw frame bytes.
    #[inline]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Consumes the frame and returns its underlying byte buffer (useful for returning to a [`crate::BufferPool`]).
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    /// Borrows a zero-copy `ImageView<Gray8>` if `format == PixelFormat::Gray8`.
    pub fn as_gray_view(&self) -> Result<ImageView<'_, Gray8>> {
        self.as_typed_view::<Gray8>()
    }

    /// Borrows a zero-copy `ImageView<Rgb8>` if `format == PixelFormat::Rgb8`.
    pub fn as_rgb_view(&self) -> Result<ImageView<'_, Rgb8>> {
        self.as_typed_view::<Rgb8>()
    }

    /// Borrows a zero-copy `ImageView<Bgr8>` if `format == PixelFormat::Bgr8`.
    pub fn as_bgr_view(&self) -> Result<ImageView<'_, Bgr8>> {
        self.as_typed_view::<Bgr8>()
    }

    /// Borrows a zero-copy `ImageView<Rgba8>` if `format == PixelFormat::Rgba8`.
    pub fn as_rgba_view(&self) -> Result<ImageView<'_, Rgba8>> {
        self.as_typed_view::<Rgba8>()
    }

    /// Borrows a zero-copy `ImageView<Bgra8>` if `format == PixelFormat::Bgra8`.
    pub fn as_bgra_view(&self) -> Result<ImageView<'_, Bgra8>> {
        self.as_typed_view::<Bgra8>()
    }

    fn as_typed_view<P: Pixel<Subpixel = u8>>(&self) -> Result<ImageView<'_, P>> {
        if self.format != P::FORMAT {
            return Err(VisionError::UnsupportedFormat(self.format));
        }
        ImageView::new(&self.data, self.width, self.height, self.stride_bytes)
    }
}
