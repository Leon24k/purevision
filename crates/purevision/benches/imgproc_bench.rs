//! Criterion benchmarks for core `purevision` operators on 640x480 frames.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use purevision::prelude::*;

fn bench_imgproc(c: &mut Criterion) {
    let mut src = SyntheticSource::new(640, 480, 60.0).unwrap();
    let frame1 = src.next_frame().unwrap().unwrap();
    let frame2 = src.next_frame().unwrap().unwrap();

    let gray1 = frame_to_gray(&frame1).unwrap();
    let gray2 = frame_to_gray(&frame2).unwrap();
    let mut dst = Image::<Gray8>::new(640, 480).unwrap();

    c.bench_function("rgb_to_gray_into_640x480", |b| {
        b.iter(|| {
            frame_to_gray_into(black_box(&frame1), &mut dst).unwrap();
        });
    });

    c.bench_function("gaussian_blur_into_640x480_s1.4", |b| {
        b.iter(|| {
            gaussian_blur_into(black_box(gray1.as_view()), &mut dst, 1.4).unwrap();
        });
    });

    c.bench_function("canny_into_640x480", |b| {
        b.iter(|| {
            canny_into(black_box(gray1.as_view()), &mut dst, 40.0, 100.0).unwrap();
        });
    });

    c.bench_function("fast9_nms_640x480", |b| {
        b.iter(|| {
            let kps = detect_fast(black_box(gray1.as_view()), 30, true).unwrap();
            black_box(kps)
        });
    });

    let seed_pts: Vec<Point2f> = good_features_to_track(
        gray1.as_view(),
        ShiTomasiParams {
            max_corners: 40,
            ..ShiTomasiParams::default()
        },
    )
    .unwrap()
    .into_iter()
    .map(|kp| kp.pt)
    .collect();

    c.bench_function("morph_open_r2_640x480", |b| {
        b.iter(|| {
            morphology_into(black_box(gray1.as_view()), &mut dst, MorphOp::Open, 2).unwrap();
        });
    });

    let mut half = Image::<Gray8>::new(320, 240).unwrap();
    c.bench_function("resize_bilinear_640x480_to_320x240", |b| {
        b.iter(|| {
            resize_into(
                black_box(gray1.as_view()),
                &mut half,
                320,
                240,
                Interpolation::Bilinear,
            )
            .unwrap();
        });
    });

    let mut rgb = Image::<Rgb8>::new(640, 480).unwrap();
    let yuyv = {
        let mut data = Vec::with_capacity(640 * 480 * 2);
        for px in gray1.as_raw_slice().as_chunks::<2>().0 {
            data.extend_from_slice(&[px[0], 128, px[1], 128]);
        }
        Frame::new(data, 640, 480, 640 * 2, PixelFormat::Yuyv, 0, 0).unwrap()
    };
    c.bench_function("yuyv_to_rgb_640x480", |b| {
        b.iter(|| frame_to_rgb_into(black_box(&yuyv), &mut rgb).unwrap());
    });

    c.bench_function("orb_500_640x480", |b| {
        b.iter(|| {
            let out =
                detect_and_compute_orb(black_box(gray1.as_view()), OrbParams::default()).unwrap();
            black_box(out)
        });
    });

    c.bench_function("pyr_lk_40pts_640x480", |b| {
        b.iter(|| {
            let flow = calc_optical_flow_pyr_lk(
                black_box(gray1.as_view()),
                black_box(gray2.as_view()),
                black_box(&seed_pts),
                LkParams::default(),
            )
            .unwrap();
            black_box(flow)
        });
    });
}

fn bench_geometry(c: &mut Criterion) {
    let mut src = SyntheticSource::new(640, 480, 60.0).unwrap();
    let gray = frame_to_gray(&src.next_frame().unwrap().unwrap()).unwrap();
    let mut dst = Image::<Gray8>::new(640, 480).unwrap();
    let tilt = Homography::from_rows([[0.95, 0.1, 10.0], [-0.08, 0.97, 5.0], [1e-4, 5e-5, 1.0]]);
    c.bench_function("warp_perspective_bilinear_640x480", |b| {
        b.iter(|| {
            warp_perspective_into(
                black_box(gray.as_view()),
                &mut dst,
                640,
                480,
                &tilt,
                Interpolation::Bilinear,
            )
            .unwrap();
        });
    });

    let src_pts: Vec<Point2f> = (0..200)
        .map(|i| Point2f::new((i * 37 % 640) as f32, (i * 53 % 480) as f32))
        .collect();
    let mut dst_pts: Vec<Point2f> = src_pts.iter().map(|&p| tilt.apply(p).unwrap()).collect();
    for p in dst_pts.iter_mut().step_by(3) {
        p.x += 50.0; // 33% outliers
    }
    c.bench_function("find_homography_200pts_33pct_outliers", |b| {
        b.iter(|| black_box(find_homography(&src_pts, &dst_pts, RansacParams::default()).unwrap()));
    });
}

fn bench_lk_reused_pyramids(c: &mut Criterion) {
    let mut src = SyntheticSource::new(640, 480, 60.0).unwrap();
    let gray1 = frame_to_gray(&src.next_frame().unwrap().unwrap()).unwrap();
    let gray2 = frame_to_gray(&src.next_frame().unwrap().unwrap()).unwrap();
    let pts: Vec<Point2f> = good_features_to_track(
        gray1.as_view(),
        ShiTomasiParams {
            max_corners: 40,
            ..ShiTomasiParams::default()
        },
    )
    .unwrap()
    .into_iter()
    .map(|kp| kp.pt)
    .collect();
    let prev_pyr = build_gaussian_pyramid(gray1.as_view(), 3).unwrap();
    let mut next_pyr = Vec::new();

    // Steady-state video cost: one pyramid build (next frame) + tracking, forward-backward checked.
    c.bench_function("pyr_lk_40pts_fb_reused_pyramid_640x480", |b| {
        b.iter(|| {
            build_gaussian_pyramid_into(black_box(gray2.as_view()), 3, &mut next_pyr).unwrap();
            let params = LkParams {
                fb_max_error: Some(1.0),
                ..LkParams::default()
            };
            black_box(
                calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, &pts, params).unwrap(),
            )
        });
    });
}

fn bench_tracking(c: &mut Criterion) {
    let mut src = SyntheticSource::new(640, 480, 60.0).unwrap();
    let gray1 = frame_to_gray(&src.next_frame().unwrap().unwrap()).unwrap();
    let gray2 = frame_to_gray(&src.next_frame().unwrap().unwrap()).unwrap();
    let mut bg = BackgroundSubtractor::new(BackgroundParams::default()).unwrap();
    let mut mask = Image::<Gray8>::new(640, 480).unwrap();
    bg.apply(gray1.as_view(), &mut mask).unwrap();
    c.bench_function("background_subtractor_640x480", |b| {
        b.iter(|| bg.apply(black_box(gray2.as_view()), &mut mask).unwrap());
    });

    // 30 objects moving diagonally, one SORT update per iteration.
    let mut tracker = MultiObjectTracker::new(SortParams::default()).unwrap();
    let mut t = 0.0_f32;
    c.bench_function("sort_update_30_objects", |b| {
        b.iter(|| {
            t += 1.0;
            let dets: Vec<BBox> = (0..30)
                .map(|i| {
                    BBox::new(
                        i as f32 * 40.0 + t % 20.0,
                        i as f32 * 15.0 + t % 10.0,
                        24.0,
                        24.0,
                    )
                })
                .collect();
            black_box(tracker.update(&dets));
        });
    });
}

criterion_group!(
    benches,
    bench_imgproc,
    bench_geometry,
    bench_lk_reused_pyramids,
    bench_tracking
);
criterion_main!(benches);
