//! Runs every pipeline on live camera frames (headless, nothing is saved) and prints statistics.
//! A quick way to check the library on real footage and real hardware.
//!
//! ```text
//! cargo run --release --example camera_check --features camera [-- <device_index> [frames]]
//! ```

use std::time::{Duration, Instant};

use purevision::prelude::*;

#[allow(clippy::too_many_lines)] // one linear script
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let device_index: u32 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let frames: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(120);

    // Camera handles are not `Send`: open the camera on the capture thread itself.
    let capture = LatestFrameCapture::spawn_with(move || {
        let camera = CameraSource::open(CameraConfig {
            device_index,
            resolution: Some(Size::new(640, 480)),
        })?;
        println!("camera mode: {}", camera.camera_format());
        Ok(camera)
    })?;

    let lk = LkParams {
        fb_max_error: Some(1.0),
        ..LkParams::default()
    };
    let (mut gray, mut blurred) = (Image::<Gray8>::new(1, 1)?, Image::<Gray8>::new(1, 1)?);
    let (mut edges, mut mask, mut clean) = (
        Image::<Gray8>::new(1, 1)?,
        Image::<Gray8>::new(1, 1)?,
        Image::<Gray8>::new(1, 1)?,
    );
    let (mut prev_pyr, mut next_pyr) = (Vec::new(), Vec::new());
    let mut points: Vec<Point2f> = Vec::new();
    let mut prev_orb: Option<(Vec<KeyPoint>, Vec<BinaryDescriptor>)> = None;
    let mut bg = BackgroundSubtractor::new(BackgroundParams::default())?;
    let mut tracker = MultiObjectTracker::new(SortParams::default())?;

    // Sums over all frames: [edge px, contours, lines, fast, orb, matches, inliers, lk kept, tracks].
    let mut sums = [0_usize; 9];
    let mut busy = Duration::ZERO;
    for n in 0..frames {
        let Some(frame) = capture.recv_timeout(Duration::from_secs(5))? else {
            return Err("camera produced no frame within 5 s".into());
        };
        let start = Instant::now();
        frame_to_gray_into(&frame, &mut gray)?;
        let (w, h) = (gray.width(), gray.height());
        if mask.width() != w || mask.height() != h {
            mask = Image::new(w, h)?;
        }
        gaussian_blur_into(gray.as_view(), &mut blurred, 1.4)?;
        canny_into(blurred.as_view(), &mut edges, 50.0, 150.0)?;
        sums[0] += edges.as_raw_slice().iter().filter(|&&e| e != 0).count();
        sums[1] += find_contours(edges.as_view())?.len();
        sums[2] += hough_lines(edges.as_view(), 1.0, std::f32::consts::PI / 180.0, 120)?.len();
        sums[3] += detect_fast(gray.as_view(), 20, true)?.len();

        // ORB against the previous frame: consecutive frames should match and agree on a homography.
        let orb = detect_and_compute_orb(gray.as_view(), OrbParams::default())?;
        sums[4] += orb.0.len();
        if let Some((prev_kps, prev_descs)) = &prev_orb {
            let matches = match_hamming_cross_check(prev_descs, &orb.1, 64);
            sums[5] += matches.len();
            let src: Vec<Point2f> = matches.iter().map(|m| prev_kps[m.query_idx].pt).collect();
            let dst: Vec<Point2f> = matches.iter().map(|m| orb.0[m.train_idx].pt).collect();
            if let Some(est) = find_homography(&src, &dst, RansacParams::default())? {
                sums[6] += est.inlier_count;
            }
        }
        prev_orb = Some(orb);

        // Lucas-Kanade on Shi-Tomasi corners, re-seeded when few survive.
        build_gaussian_pyramid_into(gray.as_view(), lk.pyramid_levels, &mut next_pyr)?;
        if !points.is_empty() && prev_pyr.first().map(Image::size) == Some(gray.size()) {
            let flow = calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, &points, lk)?;
            points = flow.iter().filter(|f| f.status).map(|f| f.next).collect();
            sums[7] += points.len();
        }
        std::mem::swap(&mut prev_pyr, &mut next_pyr);
        if points.len() < 40 {
            let params = ShiTomasiParams {
                max_corners: 100,
                ..ShiTomasiParams::default()
            };
            points = good_features_to_track(gray.as_view(), params)?
                .into_iter()
                .map(|k| k.pt)
                .collect();
        }

        // Background subtraction feeding the tracker.
        bg.apply(gray.as_view(), &mut mask)?;
        morphology_into(mask.as_view(), &mut clean, MorphOp::Open, 1)?;
        let detections: Vec<BBox> = find_contours(clean.as_view())?
            .into_iter()
            .filter(|c| c.bounding_box.area() >= 200)
            .map(|c| BBox::from(c.bounding_box))
            .collect();
        sums[8] += tracker.update(&detections).len();
        busy += start.elapsed();

        if n == 0 || n + 1 == frames {
            let px = gray.as_raw_slice();
            let mean = px.iter().map(|&v| f64::from(v)).sum::<f64>() / px.len() as f64;
            let (lo, hi) = (px.iter().min().unwrap_or(&0), px.iter().max().unwrap_or(&0));
            println!(
                "frame {n}: {w}x{h} {:?}, brightness mean {mean:.1} (min {lo}, max {hi})",
                frame.format()
            );
        }
    }

    let avg = |i: usize| sums[i] as f64 / frames as f64;
    println!("frames processed      {frames}");
    println!(
        "all pipelines         {:.2} ms/frame",
        busy.as_secs_f64() * 1e3 / frames as f64
    );
    println!("canny edge pixels     {:.0} /frame", avg(0));
    println!("contours              {:.1} /frame", avg(1));
    println!("hough lines           {:.1} /frame", avg(2));
    println!("FAST corners          {:.0} /frame", avg(3));
    println!("ORB keypoints         {:.0} /frame", avg(4));
    println!("ORB matches to prev   {:.0} /frame", avg(5));
    println!("homography inliers    {:.0} /frame", avg(6));
    println!("LK points kept        {:.0} /frame", avg(7));
    println!("confirmed tracks      {:.1} /frame", avg(8));
    Ok(())
}
