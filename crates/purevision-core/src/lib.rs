//! Core primitives for `purevision`: stride-aware images, zero-copy views, runtime frames,
//! geometry types, buffer pooling, and `image` crate interoperability.

mod error;
mod frame;
mod geometry;
mod image;
#[cfg(feature = "image-interop")]
mod interop;
mod pixel;
mod pool;

/// Runs `f` compiled for the best instruction set this CPU has (AVX2 / AVX-512 on `x86_64`),
/// chosen at run time, so the plain loops inside `f` auto-vectorize with wider registers.
/// Without the `simd` feature it just calls `f`. Internal plumbing shared by the operator crates.
#[doc(hidden)]
#[inline(always)]
#[allow(clippy::inline_always)] // `f` must be inlined into the dispatched function
pub fn dispatch<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "simd")]
    {
        pulp::Arch::new().dispatch(f)
    }
    #[cfg(not(feature = "simd"))]
    {
        f()
    }
}

pub use error::{Result, VisionError};
pub use frame::Frame;
pub use geometry::{Homography, Point2f, Point2i, Rect, Size};
pub use image::{Image, ImageView, ImageViewMut};
pub use pixel::{Bgr8, Bgra8, Gray8, GrayF32, Pixel, PixelFormat, Rgb8, Rgba8};
pub use pool::{BufferPool, PooledBuffer};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_image_and_zero_copy_roi() {
        let mut img = Image::<Gray8>::new_aligned(10, 8, 16).unwrap();
        assert_eq!(img.stride(), 16);
        assert!(!img.is_contiguous());

        for y in 0..8 {
            for x in 0..10 {
                img.row_mut(y)[x] = (y * 10 + x) as u8;
            }
        }

        let roi = img.as_view().subview(Rect::new(2, 3, 4, 3)).unwrap();
        assert_eq!(roi.width(), 4);
        assert_eq!(roi.height(), 3);
        assert_eq!(roi.stride(), 16);
        assert_eq!(roi.pixel(0, 0), &[32]);
        assert_eq!(roi.pixel(3, 2), &[55]);

        let packed = roi.to_owned_image();
        assert!(packed.is_contiguous());
        assert_eq!(packed.row(0), &[32, 33, 34, 35]);
    }

    #[test]
    fn buffer_pool_recycles_allocations() {
        let pool = BufferPool::new(4);
        assert_eq!(pool.cached_count(), 0);
        {
            let mut b = pool.acquire(1024);
            b[0] = 42;
        }
        assert_eq!(pool.cached_count(), 1);
        let b2 = pool.acquire(512);
        assert_eq!(b2.len(), 512);
        assert_eq!(pool.cached_count(), 0);
    }

    #[cfg(feature = "image-interop")]
    #[test]
    fn image_crate_roundtrip() {
        let mut src = Image::<Rgb8>::new(4, 3).unwrap();
        src.fill(&[10, 20, 30]);
        let rgb: ::image::RgbImage = src.clone().try_into().unwrap();
        let back: Image<Rgb8> = rgb.try_into().unwrap();
        assert_eq!(src, back);
    }
}
