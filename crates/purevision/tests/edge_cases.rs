//! Robustness sweep: every public operator on degenerate sizes (1x1, single row/column, odd sizes)
//! and on strided ROI views must return `Ok` or `Err`, never panic.

use purevision::prelude::*;

const SIZES: [(usize, usize); 9] = [
    (1, 1),
    (1, 7),
    (7, 1),
    (2, 2),
    (3, 3),
    (5, 4),
    (17, 9),
    (33, 32),
    (40, 23),
];

fn noise(w: usize, h: usize, seed: u32) -> Image<Gray8> {
    let mut s = seed | 1;
    let data = (0..w * h)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as u8
        })
        .collect();
    Image::from_vec(w, h, data).unwrap()
}

/// Runs `f` on a contiguous image and on a strided ROI view of the same size.
fn for_each_view(mut f: impl FnMut(ImageView<'_, Gray8>)) {
    for (w, h) in SIZES {
        let img = noise(w, h, (w * 31 + h) as u32);
        f(img.as_view());
        let parent = noise(w + 5, h + 3, (w + h) as u32);
        f(parent.as_view().subview(Rect::new(3, 2, w, h)).unwrap());
    }
}

#[test]
fn imgproc_operators_never_panic_on_tiny_inputs() {
    for_each_view(|v| {
        let (w, h) = (v.width(), v.height());
        let _ = gaussian_blur(v, 1.4);
        let _ = gaussian_blur(v, 0.0);
        let _ = box_blur(v, 0);
        let _ = box_blur(v, 4);
        let _ = sobel_gradients(v);
        let _ = canny(v, 20.0, 60.0);
        let _ = canny(v, 60.0, 20.0);
        for mode in [
            ThresholdMode::Binary,
            ThresholdMode::BinaryInv,
            ThresholdMode::Trunc,
            ThresholdMode::ToZero,
            ThresholdMode::ToZeroInv,
        ] {
            let _ = threshold(v, 128, 255, mode);
        }
        let _ = otsu_threshold_value(v);
        let mut dst = Image::<Gray8>::new(w, h).unwrap();
        let _ = otsu_threshold_into(v, &mut dst);
        for op in [
            MorphOp::Erode,
            MorphOp::Dilate,
            MorphOp::Open,
            MorphOp::Close,
        ] {
            let _ = morphology(v, op, 0);
            let _ = morphology(v, op, 3);
        }
        let _ = find_contours(v);
        let _ = pyr_down(v);
        let _ = build_gaussian_pyramid(v, 6);
        for interp in [Interpolation::Nearest, Interpolation::Bilinear] {
            let _ = resize(v, 1, 1, interp);
            let _ = resize(v, w * 3, h + 1, interp);
            let _ = resize(v, 0, 5, interp);
            let rot = Homography::from_rows([[0.9, -0.3, 2.0], [0.3, 0.9, -1.0], [1e-3, 0.0, 1.0]]);
            let _ = warp_perspective(v, w, h, &rot, interp);
            let degenerate = Homography::from_rows([[0.0; 3]; 3]);
            let _ = warp_perspective(v, w, h, &degenerate, interp);
        }
    });
}

#[test]
fn features_and_flow_never_panic_on_tiny_inputs() {
    for_each_view(|v| {
        let (w, h) = (v.width() as f32, v.height() as f32);
        let _ = detect_fast(v, 10, true);
        let _ = detect_fast(v, 0, false);
        let _ = good_features_to_track(v, ShiTomasiParams::default());
        let _ = detect_and_compute_orb(v, OrbParams::default());
        let kps = vec![KeyPoint::new(w / 2.0, h / 2.0, 1.0); 3];
        let (_, descs) = compute_rbrief_descriptors(v, &kps);
        let _ = match_hamming(&descs, &descs, 64, Some(0.8));
        let _ = match_hamming_cross_check(&descs, &descs, 64);

        let pts = [
            Point2f::new(0.0, 0.0),
            Point2f::new(w - 1.0, h - 1.0),
            Point2f::new(w / 2.0, h / 2.0),
            Point2f::new(-5.0, 1e9),
            Point2f::new(f32::NAN, 1.0),
        ];
        let _ = calc_optical_flow_pyr_lk(v, v, &pts, LkParams::default());
    });
}

#[test]
fn homography_estimation_handles_degenerate_point_sets() {
    let p = |x: f32, y: f32| Point2f::new(x, y);
    let params = RansacParams::default();
    assert!(find_homography(&[], &[], params).unwrap().is_none());
    assert!(find_homography(&[p(0.0, 0.0)], &[], params).is_err());
    let line: Vec<_> = (0..10).map(|i| p(i as f32, 2.0 * i as f32)).collect();
    assert!(find_homography(&line, &line, params).unwrap().is_none());
    let same = vec![p(3.0, 3.0); 8];
    assert!(find_homography(&same, &same, params).unwrap().is_none());
    let nan = vec![p(f32::NAN, 1.0); 8];
    let _ = find_homography(&nan, &nan, params);
}

#[test]
fn frame_conversions_handle_odd_sizes_for_every_format() {
    let formats = [
        PixelFormat::Gray8,
        PixelFormat::Rgb8,
        PixelFormat::Bgr8,
        PixelFormat::Rgba8,
        PixelFormat::Bgra8,
        PixelFormat::Yuyv,
        PixelFormat::Nv12,
        PixelFormat::GrayF32,
    ];
    for (w, h) in SIZES {
        for format in formats {
            let stride = format.min_row_bytes(w).unwrap() + 3;
            let rows = if format == PixelFormat::Nv12 {
                h + h.div_ceil(2)
            } else {
                h
            };
            let frame = Frame::new(vec![128; stride * rows], w, h, stride, format, 0, 0).unwrap();
            let gray = frame_to_gray(&frame);
            let rgb = frame_to_rgb(&frame);
            let nv12 = purevision::imgproc::frame_to_nv12(&frame);
            if format == PixelFormat::GrayF32 {
                assert!(gray.is_err() && rgb.is_err() && nv12.is_err());
            } else {
                assert_eq!(gray.unwrap().width(), w);
                assert_eq!(rgb.unwrap().height(), h);
                assert_eq!(nv12.unwrap().width(), w);
            }
        }
    }
}

#[test]
fn tracking_handles_tiny_frames_and_degenerate_boxes() {
    let mut bg = BackgroundSubtractor::new(BackgroundParams::default()).unwrap();
    for (w, h) in SIZES {
        let img = noise(w, h, 7);
        let mut mask = Image::<Gray8>::new(w, h).unwrap();
        bg.apply(img.as_view(), &mut mask).unwrap();
        bg.apply(img.as_view(), &mut mask).unwrap();
        let mut wrong = Image::<Gray8>::new(w + 1, h).unwrap();
        assert!(bg.apply(img.as_view(), &mut wrong).is_err());
    }
    let mut tr = MultiObjectTracker::new(SortParams::default()).unwrap();
    for _ in 0..10 {
        tr.update(&[
            BBox::new(0.0, 0.0, 0.0, 0.0),
            BBox::new(f32::INFINITY, 0.0, 1.0, 1.0),
            BBox::new(-1e30, 1e30, 1e30, 1e30),
            BBox::new(5.0, 5.0, 1.0, 1.0),
        ]);
    }
}
