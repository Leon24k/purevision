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

criterion_group!(benches, bench_imgproc);
criterion_main!(benches);
