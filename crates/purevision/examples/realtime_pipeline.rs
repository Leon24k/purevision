//! Real-time pure-Rust CV pipeline demo (headless, no camera needed):
//! `SyntheticSource -> gray -> blur -> Canny | Otsu mask -> open -> contours
//!  | pyramid (reused) -> Lucas-Kanade (forward-backward checked) -> FPS`.

use purevision::prelude::*;

fn main() -> Result<()> {
    let width = 640;
    let height = 480;
    let total_frames = 120;

    let mut source = SyntheticSource::new(width, height, 60.0)?.with_max_frames(total_frames);

    // Pre-allocate working buffers once so the main loop avoids per-frame allocations.
    let mut gray = Image::<Gray8>::new(width, height)?;
    let mut blurred = Image::<Gray8>::new(width, height)?;
    let mut edges = Image::<Gray8>::new(width, height)?;
    let mut mask = Image::<Gray8>::new(width, height)?;
    let mut clean_mask = Image::<Gray8>::new(width, height)?;
    // The previous frame's pyramid is reused instead of being rebuilt every frame.
    let (mut prev_pyr, mut next_pyr) = (Vec::new(), Vec::new());

    let lk = LkParams {
        fb_max_error: Some(1.0),
        ..LkParams::default()
    };
    let mut tracked_pts: Vec<Point2f> = Vec::new();
    let mut fps = FpsMeter::new(30);

    println!("Starting purevision real-time pipeline ({width}x{height}, {total_frames} frames)...");

    while let Some(frame) = source.next_frame()? {
        // 1. Luma straight from the captured frame.
        frame_to_gray_into(&frame, &mut gray)?;

        // 2. Edges: SIMD Gaussian blur + Canny.
        gaussian_blur_into(gray.as_view(), &mut blurred, 1.2)?;
        canny_into(blurred.as_view(), &mut edges, 35.0, 90.0)?;

        // 3. Objects: Otsu mask, morphological opening to drop specks, then contours.
        otsu_threshold_into(blurred.as_view(), &mut mask)?;
        morphology_into(mask.as_view(), &mut clean_mask, MorphOp::Open, 2)?;
        let contours = find_contours(clean_mask.as_view())?;

        // 4. Sparse tracking with Pyramidal Lucas-Kanade on reused pyramids.
        build_gaussian_pyramid_into(gray.as_view(), lk.pyramid_levels, &mut next_pyr)?;
        let (mut avg_dx, mut avg_dy, mut ok_count) = (0.0_f32, 0.0_f32, 0_usize);
        if !prev_pyr.is_empty() && !tracked_pts.is_empty() {
            let flow =
                calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, &tracked_pts, lk)?;
            tracked_pts.clear();
            for fp in flow.into_iter().filter(|fp| fp.status) {
                avg_dx += fp.next.x - fp.prev.x;
                avg_dy += fp.next.y - fp.prev.y;
                ok_count += 1;
                tracked_pts.push(fp.next);
            }
            if ok_count > 0 {
                avg_dx /= ok_count as f32;
                avg_dy /= ok_count as f32;
            }
        }
        std::mem::swap(&mut prev_pyr, &mut next_pyr);

        // Re-seed Shi-Tomasi corners if too few tracks remain.
        if tracked_pts.len() < 15 {
            let kps = good_features_to_track(
                gray.as_view(),
                ShiTomasiParams {
                    max_corners: 40,
                    quality_level: 0.02,
                    min_distance: 10.0,
                    block_radius: 1,
                },
            )?;
            tracked_pts = kps.into_iter().map(|kp| kp.pt).collect();
        }

        let current_fps = fps.tick();
        if frame.sequence() % 20 == 0 || frame.sequence() == total_frames - 1 {
            println!(
                "frame {:>3} | {:>6.1} FPS | objects: {:>2} | tracked: {:>2} | mean flow: ({:+.2}, {:+.2}) px",
                frame.sequence(),
                current_fps,
                contours.len(),
                ok_count,
                avg_dx,
                avg_dy,
            );
        }
    }

    println!(
        "Done! Average throughput: {:.1} FPS ({:.2} ms/frame)",
        fps.fps(),
        fps.avg_frame_time().as_secs_f64() * 1000.0
    );

    Ok(())
}
