//! Stride-aware owned [`Image`] and zero-copy [`ImageView`] / [`ImageViewMut`] types.

use std::marker::PhantomData;

use crate::{Pixel, Rect, Result, Size, VisionError};

/// Owned, stride-aware, compile-time pixel-typed 2D image buffer.
///
/// `stride` is measured in `P::Subpixel` elements per row (always `>= width * P::CHANNELS`).
#[derive(Debug, Clone, PartialEq)]
pub struct Image<P: Pixel> {
    data: Vec<P::Subpixel>,
    width: usize,
    height: usize,
    stride: usize,
    _marker: PhantomData<P>,
}

impl<P: Pixel> Image<P> {
    /// Allocates a zero-initialized tightly packed image of `width` x `height`.
    pub fn new(width: usize, height: usize) -> Result<Self> {
        Self::new_aligned(width, height, 1)
    }

    /// Allocates a zero-initialized image whose row stride is rounded up to a multiple of `row_align` subpixels.
    ///
    /// Useful for SIMD-aligned rows (e.g., `row_align = 32` or `64`).
    pub fn new_aligned(width: usize, height: usize, row_align: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let align = row_align.max(1);
        let min_stride = width
            .checked_mul(P::CHANNELS)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        let stride = min_stride
            .checked_add(align - 1)
            .map(|v| (v / align) * align)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        let len = stride
            .checked_mul(height)
            .ok_or(VisionError::InvalidDimensions { width, height })?;

        Ok(Self {
            data: vec![P::Subpixel::default(); len],
            width,
            height,
            stride,
            _marker: PhantomData,
        })
    }

    /// Wraps an existing tightly packed vector into an `Image<P>` without copying.
    pub fn from_vec(width: usize, height: usize, data: Vec<P::Subpixel>) -> Result<Self> {
        let stride = width
            .checked_mul(P::CHANNELS)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        Self::from_vec_with_stride(width, height, stride, data)
    }

    /// Wraps an existing strided vector into an `Image<P>` without copying.
    pub fn from_vec_with_stride(
        width: usize,
        height: usize,
        stride: usize,
        data: Vec<P::Subpixel>,
    ) -> Result<Self> {
        validate_layout::<P>(width, height, stride, data.len())?;
        Ok(Self {
            data,
            width,
            height,
            stride,
            _marker: PhantomData,
        })
    }

    /// Ensures this image has dimensions `width` x `height` (tightly packed), reusing capacity when possible.
    ///
    /// This avoids heap reallocations in real-time processing loops.
    pub fn resize_or_alloc(&mut self, width: usize, height: usize) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let stride = width
            .checked_mul(P::CHANNELS)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        let len = stride
            .checked_mul(height)
            .ok_or(VisionError::InvalidDimensions { width, height })?;

        if self.width == width
            && self.height == height
            && self.stride == stride
            && self.data.len() == len
        {
            return Ok(());
        }

        self.data.resize(len, P::Subpixel::default());
        self.width = width;
        self.height = height;
        self.stride = stride;
        Ok(())
    }

    /// Image width in pixels.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Image dimensions as [`Size`].
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    /// Row stride in `P::Subpixel` elements.
    #[inline]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Returns `true` when there is no inter-row padding (`stride == width * P::CHANNELS`).
    #[inline]
    pub const fn is_contiguous(&self) -> bool {
        self.stride == self.width * P::CHANNELS
    }

    /// Raw underlying storage slice (may include row padding).
    #[inline]
    pub fn as_raw_slice(&self) -> &[P::Subpixel] {
        &self.data
    }

    /// Mutable raw underlying storage slice (may include row padding).
    #[inline]
    pub fn as_raw_slice_mut(&mut self) -> &mut [P::Subpixel] {
        &mut self.data
    }

    /// Consumes the image and returns the backing vector.
    #[inline]
    pub fn into_vec(self) -> Vec<P::Subpixel> {
        self.data
    }

    /// Borrows an immutable zero-copy [`ImageView`] over the entire image.
    #[inline]
    pub fn as_view(&self) -> ImageView<'_, P> {
        ImageView {
            data: &self.data,
            width: self.width,
            height: self.height,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Borrows a mutable zero-copy [`ImageViewMut`] over the entire image.
    #[inline]
    pub fn as_view_mut(&mut self) -> ImageViewMut<'_, P> {
        ImageViewMut {
            data: &mut self.data,
            width: self.width,
            height: self.height,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Returns the active pixel subpixels of row `y` (excluding any trailing stride padding).
    #[inline]
    pub fn row(&self, y: usize) -> &[P::Subpixel] {
        let start = y * self.stride;
        &self.data[start..start + self.width * P::CHANNELS]
    }

    /// Returns a mutable slice of row `y` (excluding any trailing stride padding).
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [P::Subpixel] {
        let start = y * self.stride;
        &mut self.data[start..start + self.width * P::CHANNELS]
    }

    /// Fills all active pixels with a single repeated channel slice `pixel` (length must equal `P::CHANNELS`).
    ///
    /// # Panics
    ///
    /// If `pixel.len() != P::CHANNELS`.
    pub fn fill(&mut self, pixel: &[P::Subpixel]) {
        assert_eq!(
            pixel.len(),
            P::CHANNELS,
            "pixel slice length must equal CHANNELS"
        );
        for y in 0..self.height {
            let row = self.row_mut(y);
            for chunk in row.chunks_exact_mut(P::CHANNELS) {
                chunk.copy_from_slice(pixel);
            }
        }
    }

    /// Copies this image into a tightly packed contiguous [`Image<P>`].
    #[must_use]
    pub fn to_contiguous(&self) -> Self {
        if self.is_contiguous() {
            return self.clone();
        }
        let row_len = self.width * P::CHANNELS;
        let mut out = Vec::with_capacity(row_len * self.height);
        for y in 0..self.height {
            out.extend_from_slice(self.row(y));
        }
        Self {
            data: out,
            width: self.width,
            height: self.height,
            stride: row_len,
            _marker: PhantomData,
        }
    }
}

/// Zero-copy, lifetime-bound immutable 2D image view supporting arbitrary row strides and ROIs.
#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a, P: Pixel> {
    data: &'a [P::Subpixel],
    width: usize,
    height: usize,
    stride: usize,
    _marker: PhantomData<P>,
}

impl<'a, P: Pixel> ImageView<'a, P> {
    /// Creates a new validated `ImageView` from a slice and stride.
    pub fn new(
        data: &'a [P::Subpixel],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self> {
        validate_layout::<P>(width, height, stride, data.len())?;
        Ok(Self {
            data,
            width,
            height,
            stride,
            _marker: PhantomData,
        })
    }

    /// View width in pixels.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// View height in pixels.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// View dimensions as [`Size`].
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    /// Row stride in `P::Subpixel` elements.
    #[inline]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Returns `true` when rows are packed tightly with no stride padding.
    #[inline]
    pub const fn is_contiguous(&self) -> bool {
        self.stride == self.width * P::CHANNELS
    }

    /// Returns a flat slice if the view is contiguous, or `None` if rows are strided.
    #[inline]
    pub fn as_contiguous_slice(&self) -> Option<&'a [P::Subpixel]> {
        if self.is_contiguous() {
            Some(&self.data[..self.width * self.height * P::CHANNELS])
        } else {
            None
        }
    }

    /// Returns row `y` (length `width * P::CHANNELS`).
    #[inline]
    pub fn row(&self, y: usize) -> &'a [P::Subpixel] {
        let start = y * self.stride;
        &self.data[start..start + self.width * P::CHANNELS]
    }

    /// Returns the subpixel slice at `(x, y)` (length `P::CHANNELS`).
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> &'a [P::Subpixel] {
        let start = y * self.stride + x * P::CHANNELS;
        &self.data[start..start + P::CHANNELS]
    }

    /// Returns an iterator over all active rows.
    #[inline]
    pub fn rows(&self) -> impl Iterator<Item = &'a [P::Subpixel]> {
        let row_len = self.width * P::CHANNELS;
        let stride = self.stride;
        let data = self.data;
        (0..self.height).map(move |y| {
            let start = y * stride;
            &data[start..start + row_len]
        })
    }

    /// Returns an **O(1) zero-copy** sub-view cropped to `roi`.
    pub fn subview(&self, roi: Rect) -> Result<Self> {
        if roi.is_empty() || roi.right() > self.width || roi.bottom() > self.height {
            return Err(VisionError::RoiOutOfBounds {
                x: roi.x,
                y: roi.y,
                w: roi.width,
                h: roi.height,
                img_w: self.width,
                img_h: self.height,
            });
        }
        let offset = roi.y * self.stride + roi.x * P::CHANNELS;
        let needed = (roi.height - 1) * self.stride + roi.width * P::CHANNELS;
        Ok(Self {
            data: &self.data[offset..offset + needed],
            width: roi.width,
            height: roi.height,
            stride: self.stride,
            _marker: PhantomData,
        })
    }

    /// Materializes a tightly packed owned copy of this view.
    pub fn to_owned_image(&self) -> Image<P> {
        let row_len = self.width * P::CHANNELS;
        let mut out = Vec::with_capacity(row_len * self.height);
        for y in 0..self.height {
            out.extend_from_slice(self.row(y));
        }
        Image {
            data: out,
            width: self.width,
            height: self.height,
            stride: row_len,
            _marker: PhantomData,
        }
    }
}

/// Zero-copy, lifetime-bound mutable 2D image view supporting arbitrary row strides and ROIs.
#[derive(Debug)]
pub struct ImageViewMut<'a, P: Pixel> {
    data: &'a mut [P::Subpixel],
    width: usize,
    height: usize,
    stride: usize,
    _marker: PhantomData<P>,
}

impl<'a, P: Pixel> ImageViewMut<'a, P> {
    /// Creates a new validated mutable image view.
    pub fn new(
        data: &'a mut [P::Subpixel],
        width: usize,
        height: usize,
        stride: usize,
    ) -> Result<Self> {
        validate_layout::<P>(width, height, stride, data.len())?;
        Ok(Self {
            data,
            width,
            height,
            stride,
            _marker: PhantomData,
        })
    }

    /// View width in pixels.
    #[inline]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// View height in pixels.
    #[inline]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// View dimensions as [`Size`].
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    /// Row stride in `P::Subpixel` elements.
    #[inline]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Downgrades to an immutable [`ImageView`].
    #[inline]
    pub fn as_view(&self) -> ImageView<'_, P> {
        ImageView {
            data: self.data,
            width: self.width,
            height: self.height,
            stride: self.stride,
            _marker: PhantomData,
        }
    }

    /// Returns row `y` immutably.
    #[inline]
    pub fn row(&self, y: usize) -> &[P::Subpixel] {
        let start = y * self.stride;
        &self.data[start..start + self.width * P::CHANNELS]
    }

    /// Returns row `y` mutably.
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [P::Subpixel] {
        let start = y * self.stride;
        &mut self.data[start..start + self.width * P::CHANNELS]
    }

    /// Returns the subpixel slice at `(x, y)` mutably.
    #[inline]
    pub fn pixel_mut(&mut self, x: usize, y: usize) -> &mut [P::Subpixel] {
        let start = y * self.stride + x * P::CHANNELS;
        &mut self.data[start..start + P::CHANNELS]
    }

    /// Returns a zero-copy mutable sub-view cropped to `roi`.
    pub fn subview_mut(&mut self, roi: Rect) -> Result<ImageViewMut<'_, P>> {
        if roi.is_empty() || roi.right() > self.width || roi.bottom() > self.height {
            return Err(VisionError::RoiOutOfBounds {
                x: roi.x,
                y: roi.y,
                w: roi.width,
                h: roi.height,
                img_w: self.width,
                img_h: self.height,
            });
        }
        let offset = roi.y * self.stride + roi.x * P::CHANNELS;
        let needed = (roi.height - 1) * self.stride + roi.width * P::CHANNELS;
        Ok(ImageViewMut {
            data: &mut self.data[offset..offset + needed],
            width: roi.width,
            height: roi.height,
            stride: self.stride,
            _marker: PhantomData,
        })
    }
}

fn validate_layout<P: Pixel>(width: usize, height: usize, stride: usize, len: usize) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidDimensions { width, height });
    }
    let min_stride = width
        .checked_mul(P::CHANNELS)
        .ok_or(VisionError::InvalidDimensions { width, height })?;
    if stride < min_stride {
        return Err(VisionError::InvalidStride { stride, min_stride });
    }
    // Note: the last row only strictly requires `min_stride` elements (supports ROI subviews safely).
    let expected = (height - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(min_stride))
        .ok_or(VisionError::InvalidDimensions { width, height })?;
    if len < expected {
        return Err(VisionError::BufferTooSmall {
            actual: len,
            expected,
        });
    }
    Ok(())
}
