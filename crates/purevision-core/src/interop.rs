//! Interoperability with the Rust `image` crate (`DynamicImage`, `GrayImage`, `RgbImage`, `RgbaImage`).

use image::{DynamicImage, GrayImage, RgbImage, RgbaImage};

use crate::{Frame, Gray8, Image, PixelFormat, Result, Rgb8, Rgba8, VisionError};

impl TryFrom<GrayImage> for Image<Gray8> {
    type Error = VisionError;

    fn try_from(img: GrayImage) -> Result<Self> {
        let (w, h) = img.dimensions();
        Self::from_vec(w as usize, h as usize, img.into_raw())
    }
}

impl TryFrom<RgbImage> for Image<Rgb8> {
    type Error = VisionError;

    fn try_from(img: RgbImage) -> Result<Self> {
        let (w, h) = img.dimensions();
        Self::from_vec(w as usize, h as usize, img.into_raw())
    }
}

impl TryFrom<RgbaImage> for Image<Rgba8> {
    type Error = VisionError;

    fn try_from(img: RgbaImage) -> Result<Self> {
        let (w, h) = img.dimensions();
        Self::from_vec(w as usize, h as usize, img.into_raw())
    }
}

impl TryFrom<Image<Gray8>> for GrayImage {
    type Error = VisionError;

    fn try_from(img: Image<Gray8>) -> Result<Self> {
        let packed = img.to_contiguous();
        let (w, h) = (packed.width() as u32, packed.height() as u32);
        Self::from_raw(w, h, packed.into_vec()).ok_or(VisionError::InvalidDimensions {
            width: w as usize,
            height: h as usize,
        })
    }
}

impl TryFrom<Image<Rgb8>> for RgbImage {
    type Error = VisionError;

    fn try_from(img: Image<Rgb8>) -> Result<Self> {
        let packed = img.to_contiguous();
        let (w, h) = (packed.width() as u32, packed.height() as u32);
        Self::from_raw(w, h, packed.into_vec()).ok_or(VisionError::InvalidDimensions {
            width: w as usize,
            height: h as usize,
        })
    }
}

impl TryFrom<Image<Rgba8>> for RgbaImage {
    type Error = VisionError;

    fn try_from(img: Image<Rgba8>) -> Result<Self> {
        let packed = img.to_contiguous();
        let (w, h) = (packed.width() as u32, packed.height() as u32);
        Self::from_raw(w, h, packed.into_vec()).ok_or(VisionError::InvalidDimensions {
            width: w as usize,
            height: h as usize,
        })
    }
}

impl TryFrom<DynamicImage> for Frame {
    type Error = VisionError;

    fn try_from(dyn_img: DynamicImage) -> Result<Self> {
        match dyn_img {
            DynamicImage::ImageLuma8(g) => {
                let img = Image::<Gray8>::try_from(g)?;
                Ok(Self::from_u8_image(img, 0, 0))
            }
            DynamicImage::ImageRgb8(rgb) => {
                let img = Image::<Rgb8>::try_from(rgb)?;
                Ok(Self::from_u8_image(img, 0, 0))
            }
            DynamicImage::ImageRgba8(rgba) => {
                let img = Image::<Rgba8>::try_from(rgba)?;
                Ok(Self::from_u8_image(img, 0, 0))
            }
            other => {
                let img = Image::<Rgb8>::try_from(other.to_rgb8())?;
                Ok(Self::from_u8_image(img, 0, 0))
            }
        }
    }
}

impl TryFrom<&Frame> for DynamicImage {
    type Error = VisionError;

    fn try_from(frame: &Frame) -> Result<Self> {
        match frame.format() {
            PixelFormat::Gray8 => {
                let owned = frame.as_gray_view()?.to_owned_image();
                Ok(DynamicImage::ImageLuma8(GrayImage::try_from(owned)?))
            }
            PixelFormat::Rgb8 => {
                let owned = frame.as_rgb_view()?.to_owned_image();
                Ok(DynamicImage::ImageRgb8(RgbImage::try_from(owned)?))
            }
            PixelFormat::Rgba8 => {
                let owned = frame.as_rgba_view()?.to_owned_image();
                Ok(DynamicImage::ImageRgba8(RgbaImage::try_from(owned)?))
            }
            other => Err(VisionError::UnsupportedFormat(other)),
        }
    }
}
