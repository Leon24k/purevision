//! Head-to-head timing harness against `OpenCV` (see `benches/opencv_compare.py`).
//!
//! Renders a deterministic 640x480 textured scene (plus a second frame shifted by (2, 1) px),
//! saves both as PNG so `OpenCV` gets identical input, then prints the median time of each operator.
//!
//! ```text
//! cargo run --release --example bench_compare -- <out_dir>
//! python benches/opencv_compare.py <out_dir>
//! ```

use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use purevision::prelude::*;

const W: usize = 640;
const H: usize = 480;
const RUNS: usize = 60;

/// Textured scene: smooth gradients, random filled rectangles and discs, and mild noise.
fn render_scene(dx: usize, dy: usize) -> Image<Rgb8> {
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (pw, ph) = (W + 8, H + 8);
    let mut canvas = vec![[0_u8; 3]; pw * ph];
    for y in 0..ph {
        for x in 0..pw {
            canvas[y * pw + x] = [(x * 255 / pw) as u8, (y * 255 / ph) as u8, 96];
        }
    }
    for i in 0..140 {
        let (cx, cy) = ((rnd() % pw as u64) as usize, (rnd() % ph as u64) as usize);
        let (rw, rh) = (6 + (rnd() % 50) as usize, 6 + (rnd() % 50) as usize);
        let color = [rnd() as u8, rnd() as u8, rnd() as u8];
        for y in cy.saturating_sub(rh)..(cy + rh).min(ph) {
            for x in cx.saturating_sub(rw)..(cx + rw).min(pw) {
                let (ex, ey) = (x as f32 - cx as f32, y as f32 - cy as f32);
                let inside = i % 2 == 0
                    || (ex * ex) / (rw * rw) as f32 + (ey * ey) / (rh * rh) as f32 <= 1.0;
                if inside {
                    canvas[y * pw + x] = color;
                }
            }
        }
    }
    let mut data = Vec::with_capacity(W * H * 3);
    for y in 0..H {
        for x in 0..W {
            let n = (rnd() % 7) as i16 - 3;
            for c in canvas[(y + 4 - dy) * pw + x + 4 - dx] {
                data.push((i16::from(c) + n).clamp(0, 255) as u8);
            }
        }
    }
    Image::from_vec(W, H, data).expect("valid size")
}

fn median_ms(mut f: impl FnMut()) -> f64 {
    for _ in 0..5 {
        f();
    }
    let mut t: Vec<f64> = (0..RUNS)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[RUNS / 2]
}

#[allow(clippy::too_many_lines)] // flat list of timed operators
fn main() -> Result<()> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    let (rgb1, rgb2) = (render_scene(0, 0), render_scene(2, 1));
    for (img, name) in [(&rgb1, "bench_input.png"), (&rgb2, "bench_input2.png")] {
        image::RgbImage::try_from(img.clone())?
            .save(format!("{dir}/{name}"))
            .map_err(|e| VisionError::Io(e.to_string()))?;
    }
    let g1 = rgb_to_gray(rgb1.as_view())?;
    let g2 = rgb_to_gray(rgb2.as_view())?;
    let blurred = gaussian_blur(g1.as_view(), 1.4)?;
    let edges = canny(blurred.as_view(), 50.0, 150.0)?;
    // Outputs for the accuracy check in `opencv_compare.py` (same inputs, compare results).
    for (img, name) in [(&blurred, "pv_blur.png"), (&edges, "pv_canny.png")] {
        image::GrayImage::try_from(img.clone())?
            .save(format!("{dir}/{name}"))
            .map_err(|e| VisionError::Io(e.to_string()))?;
    }
    let mut mask = Image::<Gray8>::new(W, H)?;
    otsu_threshold_into(blurred.as_view(), &mut mask)?;
    let mut out = Image::<Gray8>::new(W, H)?;
    let mut half = Image::<Gray8>::new(W / 2, H / 2)?;
    let tilt = Homography::from_rows([[0.95, 0.1, 10.0], [-0.08, 0.97, 5.0], [1e-4, 5e-5, 1.0]]);
    let orb = OrbParams::default();
    let (_, descs) = detect_and_compute_orb(g1.as_view(), orb)?;
    let (_, descs2) = detect_and_compute_orb(g2.as_view(), orb)?;
    let src_pts: Vec<Point2f> = (0..200)
        .map(|i| Point2f::new((i * 37 % 640) as f32, (i * 53 % 480) as f32))
        .collect();
    let mut dst_pts: Vec<Point2f> = src_pts.iter().map(|&p| tilt.apply(p).unwrap()).collect();
    for p in dst_pts.iter_mut().step_by(3) {
        p.x += 50.0;
    }
    let st = ShiTomasiParams {
        max_corners: 40,
        min_distance: 10.0,
        ..ShiTomasiParams::default()
    };
    let lk_pts: Vec<Point2f> = good_features_to_track(g1.as_view(), st)?
        .into_iter()
        .map(|k| k.pt)
        .collect();
    let mut bg = BackgroundSubtractor::new(BackgroundParams::default())?;
    bg.apply(g1.as_view(), &mut out)?;
    let aff_m = [[0.95, 0.1, 10.0], [-0.08, 0.97, 5.0]];
    let cam_k = CameraIntrinsics::new(520.0, 520.0, 320.0, 240.0)?;
    let cam_d = Distortion::new(-0.2, 0.05, 0.001, -0.001, 0.0);
    let undist_map = RemapTable::undistort(Size::new(W, H), cam_k, cam_d, None)?;
    let undist_out = remap(g1.as_view(), &undist_map, Interpolation::Bilinear)?;
    let clahe_out = clahe(g1.as_view(), ClaheParams::default())?;
    for (img, name) in [
        (&undist_out, "pv_undistort.png"),
        (&clahe_out, "pv_clahe.png"),
    ] {
        image::GrayImage::try_from(img.clone())?
            .save(format!("{dir}/{name}"))
            .map_err(|e| VisionError::Io(e.to_string()))?;
    }
    let mut tensor_buf = Vec::with_capacity(3 * W * H);

    let mut csv = String::from("op,ms\n");
    let mut row = |name: &str, ms: f64| {
        println!("{name:<28} {ms:8.3} ms");
        let _ = writeln!(csv, "{name},{ms:.4}");
    };
    row(
        "rgb_to_gray",
        median_ms(|| rgb_to_gray_into(rgb1.as_view(), &mut out).unwrap()),
    );
    row(
        "gaussian_blur_s1.4",
        median_ms(|| {
            gaussian_blur_into(g1.as_view(), &mut out, 1.4).unwrap();
        }),
    );
    row(
        "sobel_xy_f32",
        median_ms(|| drop(black_box(sobel_gradients(g1.as_view())))),
    );
    row(
        "canny_50_150",
        median_ms(|| {
            canny_into(blurred.as_view(), &mut out, 50.0, 150.0).unwrap();
        }),
    );
    row(
        "otsu_threshold",
        median_ms(|| {
            otsu_threshold_into(blurred.as_view(), &mut out).unwrap();
        }),
    );
    row(
        "morph_open_5x5",
        median_ms(|| {
            morphology_into(mask.as_view(), &mut out, MorphOp::Open, 2).unwrap();
        }),
    );
    row(
        "resize_bilinear_320x240",
        median_ms(|| {
            resize_into(g1.as_view(), &mut half, 320, 240, Interpolation::Bilinear).unwrap();
        }),
    );
    row(
        "pyr_down",
        median_ms(|| pyr_down_into(g1.as_view(), &mut half).unwrap()),
    );
    row(
        "warp_perspective_bilinear",
        median_ms(|| {
            warp_perspective_into(g1.as_view(), &mut out, W, H, &tilt, Interpolation::Bilinear)
                .unwrap();
        }),
    );
    row(
        "warp_affine_bilinear",
        median_ms(|| {
            warp_affine_into(
                g1.as_view(),
                &mut out,
                W,
                H,
                &aff_m,
                Interpolation::Bilinear,
            )
            .unwrap();
        }),
    );
    row(
        "remap_undistort",
        median_ms(|| {
            remap_into(g1.as_view(), &mut out, &undist_map, Interpolation::Bilinear).unwrap();
        }),
    );
    row(
        "clahe_8x8",
        median_ms(|| {
            clahe_into(g1.as_view(), &mut out, ClaheParams::default()).unwrap();
        }),
    );
    row(
        "rgb_to_chw_tensor",
        median_ms(|| {
            rgb_to_tensor_f32_into(
                rgb1.as_view(),
                &mut tensor_buf,
                TensorLayout::Chw,
                TensorNorm::IMAGENET,
            )
            .unwrap();
        }),
    );
    row(
        "hough_lines_t80",
        median_ms(|| {
            drop(black_box(hough_lines(
                edges.as_view(),
                1.0,
                std::f32::consts::PI / 180.0,
                80,
            )));
        }),
    );
    row(
        "find_contours_external",
        median_ms(|| drop(black_box(find_contours(mask.as_view())))),
    );
    row(
        "fast9_t20_nms",
        median_ms(|| drop(black_box(detect_fast(g1.as_view(), 20, true)))),
    );
    row(
        "good_features_40",
        median_ms(|| {
            drop(black_box(good_features_to_track(g1.as_view(), st)));
        }),
    );
    row(
        "orb_500",
        median_ms(|| drop(black_box(detect_and_compute_orb(g1.as_view(), orb)))),
    );
    row(
        "match_hamming_crosscheck",
        median_ms(|| {
            drop(black_box(match_hamming_cross_check(&descs, &descs2, 256)));
        }),
    );
    row(
        "find_homography_ransac_200",
        median_ms(|| {
            drop(black_box(find_homography(
                &src_pts,
                &dst_pts,
                RansacParams::default(),
            )));
        }),
    );
    row(
        "lk_40pts_3levels",
        median_ms(|| {
            drop(black_box(calc_optical_flow_pyr_lk(
                g1.as_view(),
                g2.as_view(),
                &lk_pts,
                LkParams::default(),
            )));
        }),
    );
    row(
        "background_subtraction",
        median_ms(|| {
            bg.apply(g2.as_view(), &mut out).unwrap();
        }),
    );

    std::fs::write(format!("{dir}/purevision.csv"), csv)
        .map_err(|e| VisionError::Io(e.to_string()))?;
    println!(
        "wrote {dir}/purevision.csv ({} worker threads)",
        std::thread::available_parallelism().map_or(1, usize::from)
    );
    Ok(())
}
