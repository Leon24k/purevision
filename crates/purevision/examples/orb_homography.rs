//! Feature matching + robust homography (planar object / image alignment):
//! `ORB -> cross-check Hamming matching -> RANSAC homography -> warp`.
//!
//! ```text
//! cargo run --release -p purevision --example orb_homography                 # synthetic scene
//! cargo run --release -p purevision --example orb_homography -- a.png b.jpg  # your own images
//! ```
//!
//! With two images, prints the homography mapping the first onto the second and writes
//! `aligned.png` (the first image warped into the second's frame).

use std::time::Instant;

use purevision::prelude::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (a, b, truth) = match args.as_slice() {
        [pa, pb] => (load_gray(pa)?, load_gray(pb)?, None),
        _ => synthetic_pair()?,
    };

    let t0 = Instant::now();
    let (ka, da) = detect_and_compute_orb(a.as_view(), OrbParams::default())?;
    let (kb, db) = detect_and_compute_orb(b.as_view(), OrbParams::default())?;
    let t_orb = t0.elapsed();

    let t1 = Instant::now();
    let matches = match_hamming_cross_check(&da, &db, 64);
    let src: Vec<Point2f> = matches.iter().map(|m| ka[m.query_idx].pt).collect();
    let dst: Vec<Point2f> = matches.iter().map(|m| kb[m.train_idx].pt).collect();
    let estimate = find_homography(&src, &dst, RansacParams::default())?;
    let t_match = t1.elapsed();

    println!(
        "keypoints: {} / {} | cross-checked matches: {} | ORB {:.1} ms, match+RANSAC {:.1} ms",
        ka.len(),
        kb.len(),
        matches.len(),
        t_orb.as_secs_f64() * 1e3,
        t_match.as_secs_f64() * 1e3,
    );
    let Some(est) = estimate else {
        println!("no consistent homography found");
        return Ok(());
    };
    println!("inliers: {} / {}", est.inlier_count, matches.len());
    for row in est.homography.m {
        println!("  [{:>10.4} {:>10.4} {:>10.4}]", row[0], row[1], row[2]);
    }

    if let Some(truth) = truth {
        let corners = [(0.0, 0.0), (319.0, 0.0), (0.0, 239.0), (319.0, 239.0)];
        let worst = corners
            .iter()
            .map(|&(x, y)| {
                let p = Point2f::new(x, y);
                est.homography
                    .apply(p)
                    .zip(truth.apply(p))
                    .map_or(f32::INFINITY, |(e, t)| e.distance(t))
            })
            .fold(0.0_f32, f32::max);
        println!("max corner error vs ground truth: {worst:.2} px");
        if worst > 2.0 {
            eprintln!("error: homography error above 2 px");
            std::process::exit(1);
        }
    } else {
        let aligned = warp_perspective(
            a.as_view(),
            b.width(),
            b.height(),
            &est.homography,
            Interpolation::Bilinear,
        )?;
        let out: image::GrayImage = aligned.try_into()?;
        out.save("aligned.png")?;
        println!("wrote aligned.png");
    }
    Ok(())
}

fn load_gray(path: &str) -> std::result::Result<Image<Gray8>, Box<dyn std::error::Error>> {
    Ok(image::open(path)?.into_luma8().try_into()?)
}

/// A random-rectangle scene and a perspective-warped copy with known ground truth.
fn synthetic_pair() -> Result<(Image<Gray8>, Image<Gray8>, Option<Homography>)> {
    let (w, h) = (320, 240);
    let mut scene = Image::<Gray8>::new(w, h)?;
    scene.fill(&[128]);
    let mut state = 7_u32;
    let mut rand = |m: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % m
    };
    for _ in 0..70 {
        let (x, y, rw, rh, v) = (rand(w), rand(h), 6 + rand(40), 6 + rand(40), rand(256));
        for yy in y..(y + rh).min(h) {
            scene.row_mut(yy)[x..(x + rw).min(w)].fill(v as u8);
        }
    }
    let scene = gaussian_blur(scene.as_view(), 0.8)?;
    let truth = Homography::from_rows([[0.92, 0.15, 12.0], [-0.12, 0.95, 20.0], [2e-4, 1e-4, 1.0]]);
    let warped = warp_perspective(scene.as_view(), w, h, &truth, Interpolation::Bilinear)?;
    Ok((scene, warped, Some(truth)))
}
