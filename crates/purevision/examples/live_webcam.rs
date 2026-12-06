//! Live webcam demo:
//! `CameraSource (background thread) -> gray + RGB -> pyramid -> LK tracking (forward-backward checked)
//! -> overlay -> window`.
//!
//! ```text
//! cargo run --release -p purevision --example live_webcam --features camera [-- <device_index> [max_frames]]
//! ```
//!
//! Available cameras are printed at startup. Press `Esc` to quit (or pass `max_frames` to stop
//! automatically). Green dots are tracked points; they re-seed when too few survive.

use std::time::Duration;

use minifb::{Key, Window, WindowOptions};
use purevision::prelude::*;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let device_index: u32 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(0);
    let max_frames: Option<u64> = args.next().map(|s| s.parse()).transpose()?;

    for dev in list_cameras()? {
        let marker = if dev.index == device_index { '*' } else { ' ' };
        println!("{marker} camera {}: {}", dev.index, dev.name);
    }

    // Camera handles are not `Send`: open the camera on the capture thread itself.
    let mut capture = LatestFrameCapture::spawn_with(move || {
        let camera = CameraSource::open(CameraConfig {
            device_index,
            resolution: Some(Size::new(640, 480)),
        })?;
        println!("camera mode: {}", camera.camera_format());
        Ok(camera)
    })?;
    let first = capture
        .recv_timeout(Duration::from_secs(5))?
        .ok_or("camera produced no frame within 5 s")?;
    let Size { width, height } = first.size();

    let mut window = Window::new(
        "purevision live (Esc to quit)",
        width,
        height,
        WindowOptions::default(),
    )?;
    window.set_target_fps(0); // never block on the window, the camera paces the loop

    let mut gray = Image::<Gray8>::new(width, height)?;
    let mut rgb = Image::<Rgb8>::new(width, height)?;
    let (mut prev_pyr, mut next_pyr) = (Vec::new(), Vec::new());
    let mut points: Vec<Point2f> = Vec::new();
    let mut canvas: Vec<u32> = Vec::new();
    let mut fps = FpsMeter::new(30);
    let mut frames = 0_u64;
    let params = LkParams {
        fb_max_error: Some(1.0),
        ..LkParams::default()
    };

    while window.is_open()
        && !window.is_key_down(Key::Escape)
        && max_frames.is_none_or(|max| frames < max)
    {
        let Some(frame) = capture.recv_timeout(Duration::from_secs(2))? else {
            eprintln!("no frame for 2 s, camera stopped?");
            break;
        };
        frame_to_gray_into(&frame, &mut gray)?;
        frame_to_rgb_into(&frame, &mut rgb)?;
        build_gaussian_pyramid_into(gray.as_view(), params.pyramid_levels, &mut next_pyr)?;

        if !points.is_empty() && prev_pyr.first().map(Image::size) == Some(gray.size()) {
            let flow =
                calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, &points, params)?;
            points = flow.iter().filter(|f| f.status).map(|f| f.next).collect();
        }
        if points.len() < 40 {
            let corners = good_features_to_track(
                gray.as_view(),
                ShiTomasiParams {
                    max_corners: 150,
                    min_distance: 12.0,
                    ..ShiTomasiParams::default()
                },
            )?;
            points = corners.into_iter().map(|kp| kp.pt).collect();
        }
        std::mem::swap(&mut prev_pyr, &mut next_pyr);

        let (w, h) = (rgb.width(), rgb.height());
        draw_overlay(&rgb, &points, &mut canvas);
        window.update_with_buffer(&canvas, w, h)?;

        let current_fps = fps.tick();
        frames += 1;
        if frame.sequence() % 15 == 0 {
            window.set_title(&format!(
                "purevision live | {current_fps:.0} FPS | {} tracks | {} dropped (Esc to quit)",
                points.len(),
                capture.dropped_frames()
            ));
        }
    }

    capture.stop();
    println!(
        "{frames} frames, {:.1} FPS, {} tracks, {} stale frames dropped",
        fps.fps(),
        points.len(),
        capture.dropped_frames()
    );
    Ok(())
}

/// Converts `rgb` into the window's 0RGB buffer and draws a 3x3 green marker on every point.
fn draw_overlay(rgb: &Image<Rgb8>, points: &[Point2f], canvas: &mut Vec<u32>) {
    let (w, h) = (rgb.width(), rgb.height());
    canvas.clear();
    for y in 0..h {
        canvas.extend(
            rgb.row(y)
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| (u32::from(p[0]) << 16) | (u32::from(p[1]) << 8) | u32::from(p[2])),
        );
    }
    for p in points {
        let (cx, cy) = (p.x as usize, p.y as usize);
        for y in cy.saturating_sub(1)..=(cy + 1).min(h - 1) {
            for x in cx.saturating_sub(1)..=(cx + 1).min(w - 1) {
                canvas[y * w + x] = 0x00_ff_00;
            }
        }
    }
}
