//! Real-time pure-Rust CV pipeline demo:
//! `SyntheticSource -> frame_to_gray -> Gaussian blur -> Canny -> contours -> Shi-Tomasi -> Pyramidal LK Optical Flow -> FPS`.

use purevision::prelude::*;

fn main() -> Result<()> {
    let width = 640;
    let height = 480;
    let total_frames = 60;

    let mut source = SyntheticSource::new(width, height, 60.0)?.with_max_frames(total_frames);

    // Pre-allocate working buffers once so the main loop avoids per-frame allocations
    let mut prev_gray = Image::<Gray8>::new(width, height)?;
    let mut curr_gray = Image::<Gray8>::new(width, height)?;
    let mut blurred = Image::<Gray8>::new(width, height)?;
    let mut edges = Image::<Gray8>::new(width, height)?;

    let mut tracked_pts: Vec<Point2f> = Vec::new();
    let mut fps = FpsMeter::new(30);
    let mut has_prev = false;

    println!("Starting purevision real-time pipeline ({width}x{height}, {total_frames} frames)...");

    while let Some(frame) = source.next_frame()? {
        // 1. Convert captured RGB frame to grayscale in-place
        frame_to_gray_into(&frame, &mut curr_gray)?;

        // 2. Separable SIMD Gaussian blur + Canny edge detection + contours
        gaussian_blur_into(curr_gray.as_view(), &mut blurred, 1.2)?;
        canny_into(blurred.as_view(), &mut edges, 35.0, 90.0)?;
        let contours = find_contours(edges.as_view())?;

        // 3. Track sparse points with Pyramidal Lucas-Kanade optical flow
        let mut avg_dx = 0.0_f32;
        let mut avg_dy = 0.0_f32;
        let mut ok_count = 0_usize;

        if has_prev && !tracked_pts.is_empty() {
            let flow = calc_optical_flow_pyr_lk(
                prev_gray.as_view(),
                curr_gray.as_view(),
                &tracked_pts,
                LkParams::default(),
            )?;

            let mut next_pts = Vec::with_capacity(flow.len());
            for fp in flow {
                if fp.status {
                    avg_dx += fp.next.x - fp.prev.x;
                    avg_dy += fp.next.y - fp.prev.y;
                    ok_count += 1;
                    next_pts.push(fp.next);
                }
            }
            if ok_count > 0 {
                avg_dx /= ok_count as f32;
                avg_dy /= ok_count as f32;
            }
            tracked_pts = next_pts;
        }

        // Re-seed Shi-Tomasi corners if too few tracks remain
        if tracked_pts.len() < 15 {
            let kps = good_features_to_track(
                curr_gray.as_view(),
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
        if frame.sequence() % 10 == 0 || frame.sequence() == total_frames - 1 {
            println!(
                "frame {:>3} | {:>6.1} FPS | contours: {:>2} | tracked: {:>2} | mean flow: ({:+.2}, {:+.2}) px",
                frame.sequence(),
                current_fps,
                contours.len(),
                ok_count,
                avg_dx,
                avg_dy,
            );
        }

        std::mem::swap(&mut prev_gray, &mut curr_gray);
        has_prev = true;
    }

    println!(
        "Done! Average throughput: {:.1} FPS ({:.2} ms/frame)",
        fps.fps(),
        fps.avg_frame_time().as_secs_f64() * 1000.0
    );

    Ok(())
}
