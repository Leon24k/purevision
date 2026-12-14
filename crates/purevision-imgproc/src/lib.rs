//! Auto-vectorized, Rayon-parallel pure-Rust image processing operators for `purevision`.
//!
//! Every operator has an allocating form (`gaussian_blur`) and an `_into` form
//! (`gaussian_blur_into`) that writes into a caller-owned [`Image`](purevision_core::Image),
//! resizing it only when the dimensions change. All operators accept strided
//! [`ImageView`](purevision_core::ImageView)s, so zero-copy ROIs work everywhere.

pub mod calib;
pub mod canny;
pub mod clahe;
pub mod color;
pub mod contours;
pub mod corners;
pub mod draw;
pub mod filter;
pub mod hough;
pub mod morphology;
pub mod pyramid;
pub mod resize;
mod rows;
pub mod tensor;
pub mod threshold;
pub mod warp;

pub use calib::{
    CameraIntrinsics, Distortion, RemapTable, remap, remap_into, undistort, undistort_into,
    undistort_point, undistort_points,
};
pub use canny::{canny, canny_into};
pub use clahe::{ClaheParams, clahe, clahe_into};
pub use color::{
    bgr_to_gray, bgr_to_gray_into, bgra_to_gray, bgra_to_gray_into, frame_to_gray,
    frame_to_gray_into, frame_to_nv12, frame_to_rgb, frame_to_rgb_into, rgb_to_gray,
    rgb_to_gray_into, rgba_to_gray, rgba_to_gray_into,
};
pub use contours::{Contour, find_contours};
pub use corners::{corner_min_eigen_val, corner_min_eigen_val_into};
pub use draw::{draw_circle, draw_line, draw_marker, draw_pixel, draw_rect, draw_text};
pub use filter::{
    box_blur, box_blur_into, gaussian_blur, gaussian_blur_into, gaussian_kernel_1d,
    sobel_gradients, sobel_gradients_into,
};
pub use hough::{HoughLine, hough_lines};
pub use morphology::{MorphOp, dilate, erode, morphology, morphology_into};
pub use pyramid::{build_gaussian_pyramid, build_gaussian_pyramid_into, pyr_down, pyr_down_into};
pub use resize::{Interpolation, resize, resize_into};
pub use tensor::{
    LetterboxInfo, TensorLayout, TensorNorm, gray_to_tensor_f32_into, letterbox, letterbox_into,
    prepare_rgb_tensor_into, rgb_to_tensor_f32, rgb_to_tensor_f32_into,
};
pub use threshold::{
    ThresholdMode, otsu_threshold, otsu_threshold_into, otsu_threshold_value, threshold,
    threshold_into,
};
pub use warp::{warp_affine, warp_affine_into, warp_perspective, warp_perspective_into};

#[cfg(test)]
mod tests {
    use purevision_core::{Frame, Gray8, Homography, Image, ImageView, PixelFormat, Rect, Rgb8};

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

    /// Deterministic textured image with row padding (`stride > width`) to exercise strided paths.
    fn padded_noise(w: usize, h: usize) -> Image<Gray8> {
        let mut img = Image::<Gray8>::new_aligned(w, h, 64).unwrap();
        let mut state = 0x1234_5678_u32;
        for y in 0..h {
            for x in 0..w {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let blob = if (x / 9 + y / 7) % 3 == 0 { 180 } else { 40 };
                img.row_mut(y)[x] = blob + (state >> 28) as u8;
            }
        }
        img
    }

    /// Runs `op` on a zero-copy ROI and on a packed copy of the same ROI; results must match.
    fn assert_roi_matches<F>(name: &str, op: F)
    where
        F: Fn(ImageView<'_, Gray8>) -> Image<Gray8>,
    {
        let img = padded_noise(97, 83);
        let roi = img.as_view().subview(Rect::new(5, 7, 61, 53)).unwrap();
        assert!(!roi.is_contiguous());
        let packed = roi.to_owned_image();
        let a = op(roi);
        let b = op(packed.as_view());
        assert_eq!(a.size(), b.size(), "{name}: size");
        for y in 0..a.height() {
            assert_eq!(a.row(y), b.row(y), "{name}: row {y}");
        }
    }

    #[test]
    fn all_operators_work_on_strided_roi_views() {
        assert_roi_matches("gaussian", |v| gaussian_blur(v, 1.3).unwrap());
        assert_roi_matches("box", |v| box_blur(v, 2).unwrap());
        assert_roi_matches("canny", |v| canny(v, 20.0, 60.0).unwrap());
        assert_roi_matches("threshold", |v| {
            threshold(v, 100, 255, ThresholdMode::Binary).unwrap()
        });
        assert_roi_matches("erode", |v| erode(v, 2).unwrap());
        assert_roi_matches("close", |v| morphology(v, MorphOp::Close, 1).unwrap());
        assert_roi_matches("pyr_down", |v| pyr_down(v).unwrap());
        assert_roi_matches("resize", |v| {
            resize(v, 40, 31, Interpolation::Bilinear).unwrap()
        });
        assert_roi_matches("sobel_gx", |v| {
            let (gx, _) = sobel_gradients(v).unwrap();
            let mut out = Image::<Gray8>::new(v.width(), v.height()).unwrap();
            for y in 0..v.height() {
                for (o, &g) in out.row_mut(y).iter_mut().zip(gx.row(y)) {
                    *o = (g.abs() / 8.0) as u8;
                }
            }
            out
        });
    }

    #[test]
    fn large_images_take_the_parallel_path_consistently() {
        // 400x300 exceeds the parallel threshold; compare with a ROI-sized serial run.
        let mut img = Image::<Gray8>::new(400, 300).unwrap();
        for y in 0..300 {
            for x in 0..400 {
                img.row_mut(y)[x] = ((x * 7 + y * 13) % 251) as u8;
            }
        }
        let full = gaussian_blur(img.as_view(), 1.0).unwrap();
        let small_roi = img.as_view().subview(Rect::new(0, 0, 40, 30)).unwrap();
        let small = gaussian_blur(small_roi, 1.0).unwrap();
        // Interior pixels (away from the ROI's replicated border) must agree.
        for y in 5..25 {
            assert_eq!(&full.row(y)[5..35], &small.row(y)[5..35]);
        }
    }

    #[test]
    fn morphology_open_close_and_dilate() {
        let mut img = Image::<Gray8>::new(20, 20).unwrap();
        for y in 5..15 {
            for x in 5..15 {
                img.row_mut(y)[x] = 255;
            }
        }
        img.row_mut(10)[10] = 0; // hole inside the square
        img.row_mut(1)[1] = 255; // isolated speck outside

        let opened = morphology(img.as_view(), MorphOp::Open, 1).unwrap();
        assert_eq!(opened.row(1)[1], 0, "open removes speck");
        let closed = morphology(img.as_view(), MorphOp::Close, 1).unwrap();
        assert_eq!(closed.row(10)[10], 255, "close fills hole");
        assert_eq!(closed.row(1)[1], 255, "close keeps speck");

        let dilated = dilate(img.as_view(), 1).unwrap();
        assert_eq!(dilated.row(4)[4], 255);
        assert_eq!(dilated.row(3)[4], 0);
        let eroded = erode(img.as_view(), 1).unwrap();
        assert_eq!(eroded.row(5)[5], 0);
        assert_eq!(eroded.row(6)[6], 255);
    }

    #[test]
    fn resize_nearest_and_bilinear() {
        let mut img = Image::<Gray8>::new(4, 1).unwrap();
        img.row_mut(0).copy_from_slice(&[0, 100, 200, 255]);
        let up = resize(img.as_view(), 8, 2, Interpolation::Nearest).unwrap();
        assert_eq!(up.row(1), &[0, 0, 100, 100, 200, 200, 255, 255]);
        let down = resize(img.as_view(), 2, 1, Interpolation::Bilinear).unwrap();
        assert_eq!(down.row(0), &[50, 228]);
    }

    #[test]
    fn frame_to_rgb_handles_all_camera_formats() {
        // NV12 2x2: Y plane [81, 81, 81, 81], UV plane [90, 240] -> pure red.
        let nv12 = Frame::new(
            vec![81, 81, 81, 81, 90, 240],
            2,
            2,
            2,
            PixelFormat::Nv12,
            0,
            0,
        )
        .unwrap();
        let rgb = frame_to_rgb(&nv12).unwrap();
        for px in rgb.as_raw_slice().as_chunks::<3>().0 {
            assert!(px[0] >= 250 && px[1] <= 5 && px[2] <= 5, "got {px:?}");
        }

        let bgra = Frame::new(vec![1, 2, 3, 4], 1, 1, 4, PixelFormat::Bgra8, 0, 0).unwrap();
        assert_eq!(frame_to_rgb(&bgra).unwrap().row(0), &[3, 2, 1]);

        let gray = Frame::new(vec![7], 1, 1, 1, PixelFormat::Gray8, 0, 0).unwrap();
        assert_eq!(frame_to_rgb(&gray).unwrap().row(0), &[7, 7, 7]);

        // Odd-width YUYV must be rejected unless the row holds a whole macropixel.
        assert!(Frame::new(vec![0; 6], 3, 1, 6, PixelFormat::Yuyv, 0, 0).is_err());
        let odd = Frame::new(
            vec![235, 128, 235, 128, 16, 128, 16, 128],
            3,
            1,
            8,
            PixelFormat::Yuyv,
            0,
            0,
        )
        .unwrap();
        assert_eq!(
            frame_to_rgb(&odd).unwrap().row(0),
            &[255, 255, 255, 255, 255, 255, 0, 0, 0]
        );
    }

    #[test]
    fn pyramid_into_reuses_and_truncates() {
        let img = Image::<Gray8>::new(64, 48).unwrap();
        let mut pyr = Vec::new();
        build_gaussian_pyramid_into(img.as_view(), 4, &mut pyr).unwrap();
        assert_eq!(pyr.len(), 4);
        let ptr = pyr[1].as_raw_slice().as_ptr();
        build_gaussian_pyramid_into(img.as_view(), 4, &mut pyr).unwrap();
        assert_eq!(pyr[1].as_raw_slice().as_ptr(), ptr, "level buffers reused");
        build_gaussian_pyramid_into(img.as_view(), 2, &mut pyr).unwrap();
        assert_eq!(pyr.len(), 2);
    }

    #[test]
    fn warp_identity_translation_and_roundtrip() {
        let img = padded_noise(60, 50);
        let same = warp_perspective(
            img.as_view(),
            60,
            50,
            &Homography::IDENTITY,
            Interpolation::Bilinear,
        )
        .unwrap();
        for y in 0..50 {
            assert_eq!(same.row(y), img.row(y));
        }

        // Rotate 30 degrees about the center and back: interior must survive (bilinear twice).
        let (c, s) = (30_f64.to_radians().cos(), 30_f64.to_radians().sin());
        let (cx, cy) = (30.0, 25.0);
        let rot = Homography::from_rows([
            [c, -s, cx - c * cx + s * cy],
            [s, c, cy - s * cx - c * cy],
            [0.0, 0.0, 1.0],
        ]);
        let smooth = gaussian_blur(img.as_view(), 2.0).unwrap();
        let fwd =
            warp_perspective(smooth.as_view(), 60, 50, &rot, Interpolation::Bilinear).unwrap();
        let back = warp_perspective(
            fwd.as_view(),
            60,
            50,
            &rot.inverse().unwrap(),
            Interpolation::Bilinear,
        )
        .unwrap();
        for y in 18..32 {
            for x in 22..38 {
                let d = (i32::from(back.row(y)[x]) - i32::from(smooth.row(y)[x])).abs();
                assert!(d <= 6, "({x},{y}) differs by {d}");
            }
        }

        // Outside the source is black; singular matrices are rejected.
        let far = Homography::from_rows([[1.0, 0.0, 500.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let moved = warp_perspective(img.as_view(), 60, 50, &far, Interpolation::Nearest).unwrap();
        assert!(moved.as_raw_slice().iter().all(|&v| v == 0));
        let singular = Homography::from_rows([[0.0; 3]; 3]);
        assert!(
            warp_perspective(img.as_view(), 10, 10, &singular, Interpolation::Nearest).is_err()
        );
    }

    #[test]
    fn contours_match_flood_fill_reference_on_random_masks() {
        let mut seed = 0xC0FF_EE11_u64;
        let mut rnd = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for case in 0..60 {
            let (w, h) = (1 + rnd(40), 1 + rnd(30));
            let mut img = Image::<Gray8>::new(w, h).unwrap();
            let density = 1 + case % 6;
            for y in 0..h {
                for x in 0..w {
                    img.row_mut(y)[x] = if rnd(8) < density { 255 } else { 0 };
                }
            }
            // Reference: raster-order flood fill (8-connected), bbox + pixel count + start pixel.
            let mut seen = vec![false; w * h];
            let mut expected = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    if img.row(y)[x] == 0 || seen[y * w + x] {
                        continue;
                    }
                    let (mut x0, mut y0, mut x1, mut y1, mut n) = (x, y, x, y, 0);
                    let mut stack = vec![(x, y)];
                    seen[y * w + x] = true;
                    while let Some((cx, cy)) = stack.pop() {
                        n += 1;
                        (x0, y0, x1, y1) = (x0.min(cx), y0.min(cy), x1.max(cx), y1.max(cy));
                        for ny in cy.saturating_sub(1)..=(cy + 1).min(h - 1) {
                            for nx in cx.saturating_sub(1)..=(cx + 1).min(w - 1) {
                                if img.row(ny)[nx] != 0 && !seen[ny * w + nx] {
                                    seen[ny * w + nx] = true;
                                    stack.push((nx, ny));
                                }
                            }
                        }
                    }
                    expected.push(((x, y), Rect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1), n));
                }
            }
            let got = find_contours(img.as_view()).unwrap();
            assert_eq!(got.len(), expected.len(), "case {case}");
            for (c, &((sx, sy), bb, n)) in got.iter().zip(&expected) {
                assert_eq!(c.bounding_box, bb, "case {case}");
                assert_eq!((c.points[0].x as usize, c.points[0].y as usize), (sx, sy));
                assert!(c.area >= n as f32);
                for p in &c.points {
                    let (px, py) = (p.x as usize, p.y as usize);
                    assert!(bb.contains(px, py) && img.row(py)[px] != 0, "case {case}");
                }
                // Every bounding-box edge is touched by the outer boundary.
                let xs = c.points.iter().map(|p| p.x as usize);
                let ys = c.points.iter().map(|p| p.y as usize);
                assert_eq!(xs.clone().min(), Some(bb.x));
                assert_eq!(xs.max(), Some(bb.right() - 1));
                assert_eq!(ys.clone().min(), Some(bb.y));
                assert_eq!(ys.max(), Some(bb.bottom() - 1), "case {case}");
            }
        }
    }

    #[test]
    fn hough_finds_a_drawn_diagonal_and_rejects_bad_steps() {
        use purevision_core::Point2f;
        let mut edges = Image::<Gray8>::new(120, 120).unwrap();
        // y = x: normal at 135 degrees, through the origin.
        draw_line(
            &mut edges,
            Point2f::new(10.0, 10.0),
            Point2f::new(110.0, 110.0),
            &[255],
            1,
        );
        let step = std::f32::consts::PI / 180.0;
        let lines = hough_lines(edges.as_view(), 1.0, step, 50).unwrap();
        let best = lines[0];
        assert!(best.rho.abs() <= 1.5, "{best:?}");
        assert!(
            (best.theta - 3.0 * std::f32::consts::FRAC_PI_4).abs() < 0.03,
            "{best:?}"
        );
        assert!(best.votes >= 95);

        assert!(hough_lines(edges.as_view(), 0.0, step, 1).is_err());
        assert!(hough_lines(edges.as_view(), 1.0, f32::NAN, 1).is_err());
        assert!(hough_lines(edges.as_view(), 1e-9, 1e-9, 1).is_err()); // accumulator too large
        let blank = Image::<Gray8>::new(1, 1).unwrap();
        assert_eq!(hough_lines(blank.as_view(), 1.0, step, 0).unwrap(), vec![]);
    }

    #[test]
    fn drawing_clips_and_survives_hostile_coordinates() {
        use purevision_core::{Point2f, Rgb8};
        let mut img = Image::<Rgb8>::new(16, 12).unwrap();
        let red = [255, 0, 0];
        let p = Point2f::new;
        draw_line(&mut img, p(-1e9, -1e9), p(1e9, 1e9), &red, 1); // passes through the image
        assert_eq!(img.as_view().pixel(5, 5), &red);
        for bad in [f32::NAN, f32::INFINITY, -f32::INFINITY, 1e30] {
            draw_line(&mut img, p(bad, 0.0), p(3.0, bad), &red, 3);
            draw_rect(&mut img, p(bad, bad), p(4.0, 4.0), &red, 0);
            draw_circle(&mut img, p(bad, 2.0), 5.0, &red, 2);
            draw_circle(&mut img, p(2.0, 2.0), bad, &red, 2);
            draw_marker(&mut img, p(bad, bad), 3.0, &red, 1);
        }
        draw_pixel(&mut img, -1, 0, &red);
        draw_pixel(&mut img, 16, 0, &red);
        draw_text(&mut img, -500, -500, "far away", &red, 4);
        draw_text(
            &mut img,
            i64::MAX / 2,
            i64::MIN / 2,
            "x",
            &red,
            usize::MAX / 8,
        );

        // Text: width is 4 font pixels per character, and unknown characters still draw something.
        let mut canvas = Image::<Gray8>::new(64, 16).unwrap();
        assert_eq!(draw_text(&mut canvas, 1, 1, "AB 1", &[255], 2), 32);
        assert!(canvas.as_raw_slice().contains(&255));
        let mut tiny = Image::<Gray8>::new(1, 1).unwrap();
        draw_circle(&mut tiny, p(0.0, 0.0), 0.0, &[9], 1);
        assert_eq!(tiny.row(0)[0], 9);
    }

    #[test]
    fn affine_rotation_matches_the_perspective_warp() {
        use purevision_core::{Homography, Point2f};
        let mut src = Image::<Gray8>::new(48, 40).unwrap();
        for y in 0..40 {
            for (x, v) in src.row_mut(y).iter_mut().enumerate() {
                *v = (x * 3 + y * 2) as u8;
            }
        }
        let h = Homography::rotation(Point2f::new(24.0, 20.0), 0.3, 1.1);
        let m = [h.m[0], h.m[1]];
        let a = warp_affine(src.as_view(), 48, 40, &m, Interpolation::Bilinear).unwrap();
        let b = warp_perspective(src.as_view(), 48, 40, &h, Interpolation::Bilinear).unwrap();
        assert_eq!(a.as_raw_slice(), b.as_raw_slice());
        // The center stays put under a rotation about it.
        assert!(a.row(20)[24].abs_diff(src.row(20)[24]) <= 2);
    }

    #[test]
    fn letterbox_and_tensor_preprocess_work_on_rois() {
        use purevision_core::Point2f;
        let mut big = Image::<Rgb8>::new_aligned(80, 60, 64).unwrap();
        big.fill(&[255, 128, 0]);
        let roi = big.as_view().subview(Rect::new(4, 4, 64, 48)).unwrap();
        let (lb, info) = letterbox(roi, 64, 64, &[114, 114, 114], Interpolation::Bilinear).unwrap();
        assert_eq!((info.pad_x, info.pad_y), (0, 8));
        assert_eq!(lb.as_view().pixel(10, 2), &[114, 114, 114]); // top padding
        assert_eq!(lb.as_view().pixel(10, 20), &[255, 128, 0]); // interior
        assert_eq!(
            info.unmap_point(Point2f::new(32.0, 32.0)),
            Point2f::new(32.0, 24.0)
        );
        let (ux, uy, uw, uh) = info.unmap_xywh(10.0, 18.0, 20.0, 20.0);
        assert!((ux - 10.0).abs() < 1e-4 && (uy - 10.0).abs() < 1e-4);
        assert!((uw - 20.0).abs() < 1e-4 && (uh - 20.0).abs() < 1e-4);

        let chw = rgb_to_tensor_f32(roi, TensorLayout::Chw, TensorNorm::IMAGENET).unwrap();
        let hwc = rgb_to_tensor_f32(roi, TensorLayout::Hwc, TensorNorm::IMAGENET).unwrap();
        let plane = 64 * 48;
        assert_eq!(chw.len(), 3 * plane);
        assert_eq!(hwc.len(), 3 * plane);
        for i in 0..plane {
            assert_eq!(chw[i], hwc[i * 3]);
            assert_eq!(chw[plane + i], hwc[i * 3 + 1]);
            assert_eq!(chw[2 * plane + i], hwc[i * 3 + 2]);
        }

        // Swap RB puts blue (0) into channel 0 and red (255) into channel 2.
        let bgr = rgb_to_tensor_f32(
            roi,
            TensorLayout::Chw,
            TensorNorm::ZERO_ONE.with_swap_rb(true),
        )
        .unwrap();
        assert_eq!(bgr[0], 0.0);
        assert_eq!(bgr[2 * plane], 1.0);

        let mut g_tensor = Vec::new();
        let g = padded_noise(40, 30);
        gray_to_tensor_f32_into(g.as_view(), &mut g_tensor, 0.5, 0.5).unwrap();
        assert_eq!(g_tensor.len(), 1200);
    }

    #[test]
    fn undistort_point_and_remap_invert_brown_conrady_distortion() {
        use purevision_core::{Point2f, Size};
        let k = CameraIntrinsics::new(500.0, 500.0, 160.0, 120.0).unwrap();
        let d = Distortion::new(-0.22, 0.06, 0.001, -0.002, -0.01);

        // Point roundtrip: distort -> undistort_point recovers original pixel to < 1e-4 px.
        for &(ux, uy) in &[(40.0, 30.0), (160.0, 120.0), (280.0, 210.0)] {
            let nx = (ux - k.cx) / k.fx;
            let ny = (uy - k.cy) / k.fy;
            let (xd, yd) = d.distort_normalized(nx, ny);
            let distorted = Point2f::new((xd * k.fx + k.cx) as f32, (yd * k.fy + k.cy) as f32);
            let recovered = undistort_point(distorted, k, d, None).unwrap();
            assert!(
                (recovered.x - ux as f32).abs() < 1e-3 && (recovered.y - uy as f32).abs() < 1e-3,
                "expected ({ux}, {uy}), got {recovered:?}"
            );
        }

        // Identity distortion produces exact copy via RemapTable.
        let src = padded_noise(64, 48);
        let id_map = RemapTable::undistort(Size::new(64, 48), k, Distortion::ZERO, None).unwrap();
        let out = remap(src.as_view(), &id_map, Interpolation::Bilinear).unwrap();
        for y in 0..48 {
            assert_eq!(out.row(y), src.row(y));
        }

        // Non-zero distortion runs cleanly on both Gray8 and Rgb8 and rejects wrong size.
        let d_map = RemapTable::undistort(Size::new(64, 48), k, d, None).unwrap();
        let undist = remap(src.as_view(), &d_map, Interpolation::Bilinear).unwrap();
        assert_eq!(undist.size(), Size::new(64, 48));
        let wrong = Image::<Gray8>::new(32, 32).unwrap();
        assert!(remap(wrong.as_view(), &d_map, Interpolation::Bilinear).is_err());
    }

    #[test]
    fn clahe_expands_contrast_and_matches_strided_roi() {
        assert_roi_matches("clahe", |v| clahe(v, ClaheParams::default()).unwrap());

        let mut dark = Image::<Gray8>::new(64, 64).unwrap();
        for y in 0..64 {
            for x in 0..64 {
                dark.row_mut(y)[x] = 20 + ((x * 3 + y * 5) % 24) as u8;
            }
        }
        let eq = clahe(dark.as_view(), ClaheParams::default()).unwrap();
        let min = *eq.as_raw_slice().iter().min().unwrap();
        let max = *eq.as_raw_slice().iter().max().unwrap();
        assert!(
            max - min > 80,
            "expected CLAHE to expand 24-level range: {min}..={max}"
        );
        let ahe = clahe(
            dark.as_view(),
            ClaheParams {
                clip_limit: 0.0,
                ..ClaheParams::default()
            },
        )
        .unwrap();
        let ahe_min = *ahe.as_raw_slice().iter().min().unwrap();
        let ahe_max = *ahe.as_raw_slice().iter().max().unwrap();
        assert!(
            ahe_max - ahe_min > 200,
            "expected unclipped AHE full range: {ahe_min}..={ahe_max}"
        );
        assert!(
            clahe(
                dark.as_view(),
                ClaheParams {
                    clip_limit: -1.0,
                    ..ClaheParams::default()
                }
            )
            .is_err()
        );
    }
}
