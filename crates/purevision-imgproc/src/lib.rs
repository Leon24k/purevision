//! SIMD- and Rayon-accelerated pure-Rust image processing operators for `purevision`.

pub mod canny;
pub mod color;
pub mod contours;
pub mod filter;
pub mod pyramid;
pub mod simd;
pub mod threshold;

pub use canny::{canny, canny_into};
pub use color::{
    bgr_to_gray_into, bgra_to_gray_into, frame_to_gray, frame_to_gray_into, rgb_to_gray,
    rgb_to_gray_into, rgba_to_gray_into,
};
pub use contours::{Contour, find_contours};
pub use filter::{
    box_blur, box_blur_into, gaussian_blur, gaussian_blur_into, gaussian_kernel_1d, sobel_gradients,
};
pub use pyramid::{build_gaussian_pyramid, pyr_down};
pub use threshold::{
    ThresholdMode, otsu_threshold_into, otsu_threshold_value, threshold, threshold_into,
};

#[cfg(test)]
mod tests {
    use purevision_core::{Frame, Gray8, Image, PixelFormat, Rect, Rgb8};

    use super::*;

    #[test]
    fn color_conversion_rgb_and_yuyv() {
        let mut rgb = Image::<Rgb8>::new(4, 2).unwrap();
        rgb.fill(&[255, 255, 255]);
        let gray = rgb_to_gray(rgb.as_view()).unwrap();
        assert_eq!(gray.row(0), &[255, 255, 255, 255]);

        // YUYV frame: 2x1 with Y0=100, U=128, Y1=200, V=128
        let yuyv = Frame::new(vec![100, 128, 200, 128], 2, 1, 4, PixelFormat::Yuyv, 0, 1).unwrap();
        let g = frame_to_gray(&yuyv).unwrap();
        assert_eq!(g.row(0), &[100, 200]);
    }

    #[test]
    fn gaussian_blur_preserves_constant_image() {
        let mut img = Image::<Gray8>::new(32, 32).unwrap();
        img.fill(&[123]);
        let blurred = gaussian_blur(img.as_view(), 1.5).unwrap();
        for y in 0..32 {
            for &v in blurred.row(y) {
                assert!((i32::from(v) - 123).abs() <= 1);
            }
        }
    }

    #[test]
    fn otsu_separates_bimodal_image() {
        let mut img = Image::<Gray8>::new(20, 20).unwrap();
        for y in 0..20 {
            for x in 0..20 {
                img.row_mut(y)[x] = if x < 10 { 30 } else { 220 };
            }
        }
        let t = otsu_threshold_value(img.as_view());
        assert!((30..220).contains(&t));
    }

    #[test]
    fn canny_and_contours_detect_bright_square() {
        let mut img = Image::<Gray8>::new(64, 64).unwrap();
        for y in 16..48 {
            for x in 16..48 {
                img.row_mut(y)[x] = 255;
            }
        }

        let smoothed = gaussian_blur(img.as_view(), 1.0).unwrap();
        let edges = canny(smoothed.as_view(), 40.0, 100.0).unwrap();
        let edge_count: usize = edges
            .as_raw_slice()
            .iter()
            .fold(0, |acc, &p| acc + usize::from(p == 255));
        assert!(edge_count > 60, "expected strong edges, got {edge_count}");

        let contours = find_contours(img.as_view()).unwrap();
        assert_eq!(contours.len(), 1);
        assert_eq!(contours[0].bounding_box, Rect::new(16, 16, 32, 32));
    }

    #[test]
    fn pyramid_halves_dimensions() {
        let img = Image::<Gray8>::new(64, 48).unwrap();
        let pyr = build_gaussian_pyramid(img.as_view(), 3).unwrap();
        assert_eq!(pyr.len(), 3);
        assert_eq!((pyr[0].width(), pyr[0].height()), (64, 48));
        assert_eq!((pyr[1].width(), pyr[1].height()), (32, 24));
        assert_eq!((pyr[2].width(), pyr[2].height()), (16, 12));
    }
}
