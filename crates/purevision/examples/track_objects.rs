//! Multi-object tracking on a static camera (headless):
//! `scene -> background subtraction -> opening -> contours -> SORT tracker`.
//!
//! ```text
//! cargo run --release --example track_objects                 # prints track statistics
//! cargo run --release --example track_objects -- tracks.avi   # also writes an annotated video
//! ```

use std::collections::HashMap;

use purevision::io::MjpegAviWriter;
use purevision::prelude::*;

const W: usize = 640;
const H: usize = 480;
const FRAMES: usize = 300;

/// Bouncing squares over a textured, noisy, static background (the first frames are empty).
struct Scene {
    objects: Vec<(f32, f32, f32, f32, usize)>, // x, y, vx, vy, size
    seed: u32,
}

impl Scene {
    fn new() -> Self {
        Self {
            objects: vec![
                (40.0, 60.0, 3.0, 1.5, 36),
                (500.0, 100.0, -2.5, 2.0, 28),
                (300.0, 380.0, 1.8, -2.2, 44),
                (120.0, 300.0, 2.2, 0.0, 24),
            ],
            seed: 1,
        }
    }

    fn render(&mut self, t: usize, img: &mut Image<Gray8>) {
        for y in 0..H {
            let row = img.row_mut(y);
            for (x, px) in row.iter_mut().enumerate() {
                self.seed ^= self.seed << 13;
                self.seed ^= self.seed >> 17;
                self.seed ^= self.seed << 5;
                let texture = if (x / 16 + y / 16) % 2 == 0 { 70 } else { 100 };
                *px = (texture + (self.seed % 9) as i32 - 4) as u8;
            }
        }
        if t < 10 {
            return; // empty scene lets the background model settle
        }
        for o in &mut self.objects {
            let (x, y, size) = (o.0 as usize, o.1 as usize, o.4);
            for row in y..y + size {
                img.row_mut(row)[x..x + size].fill(220);
            }
            o.0 += o.2;
            o.1 += o.3;
            if o.0 < 1.0 || o.0 + size as f32 >= (W - 1) as f32 {
                o.2 = -o.2;
            }
            if o.1 < 1.0 || o.1 + size as f32 >= (H - 1) as f32 {
                o.3 = -o.3;
            }
        }
    }
}

fn main() -> Result<()> {
    let output = std::env::args().nth(1);
    let mut video = output
        .as_deref()
        .map(|p| MjpegAviWriter::create(p, 30.0, 85))
        .transpose()?;

    let mut scene = Scene::new();
    let mut bg = BackgroundSubtractor::new(BackgroundParams::default())?;
    let mut tracker = MultiObjectTracker::new(SortParams::default())?;
    let mut frame = Image::<Gray8>::new(W, H)?;
    let mut mask = Image::<Gray8>::new(W, H)?;
    let mut clean = Image::<Gray8>::new(W, H)?;
    let mut lifetimes: HashMap<u64, usize> = HashMap::new();
    let mut fps = FpsMeter::new(60);
    let mut total_ms = 0.0;

    for t in 0..FRAMES {
        scene.render(t, &mut frame);

        let start = std::time::Instant::now();
        bg.apply(frame.as_view(), &mut mask)?;
        morphology_into(mask.as_view(), &mut clean, MorphOp::Open, 1)?;
        let detections: Vec<BBox> = find_contours(clean.as_view())?
            .into_iter()
            .filter(|c| c.bounding_box.area() >= 100)
            .map(|c| BBox::from(c.bounding_box))
            .collect();
        let tracks = tracker.update(&detections);
        total_ms += start.elapsed().as_secs_f64() * 1e3;
        fps.tick();

        for tr in &tracks {
            *lifetimes.entry(tr.id).or_default() += 1;
        }
        if t % 50 == 0 || t == FRAMES - 1 {
            println!(
                "frame {t:3}: {} detections, {} confirmed tracks, ids {:?}",
                detections.len(),
                tracks.len(),
                tracks.iter().map(|tr| tr.id).collect::<Vec<_>>()
            );
        }

        if let Some(video) = video.as_mut() {
            let gray_as_rgb = frame.as_raw_slice().iter().flat_map(|&g| [g; 3]).collect();
            let mut rgb = Image::<Rgb8>::from_vec(W, H, gray_as_rgb)?;
            for tr in &tracks {
                const PALETTE: [[u8; 3]; 6] = [
                    [230, 60, 60],
                    [60, 200, 80],
                    [70, 120, 255],
                    [250, 200, 40],
                    [200, 80, 220],
                    [40, 210, 210],
                ];
                let color = &PALETTE[(tr.id as usize - 1) % PALETTE.len()];
                let b = tr.bbox;
                let (tl, br) = (
                    Point2f::new(b.x - 4.0, b.y - 4.0),
                    Point2f::new(b.x + b.width + 4.0, b.y + b.height + 4.0),
                );
                draw_rect(&mut rgb, tl, br, color, 2);
                let label = format!("ID {}", tr.id);
                draw_text(&mut rgb, tl.x as i64, tl.y as i64 - 14, &label, color, 2);
            }
            let rgb = rgb.into_vec();
            video.write_frame(&Frame::new(
                rgb,
                W,
                H,
                W * 3,
                PixelFormat::Rgb8,
                0,
                t as u64,
            )?)?;
        }
    }
    if let Some(mut video) = video {
        video.finish()?;
    }

    let mut ids: Vec<_> = lifetimes.into_iter().collect();
    ids.sort_unstable();
    println!("track id -> frames reported: {ids:?}");
    if ids.len() != 4 {
        eprintln!("error: expected 4 stable track ids for the 4 objects");
        std::process::exit(1);
    }
    println!(
        "pipeline (bg-sub + open + contours + SORT): {:.2} ms/frame avg at {W}x{H}",
        total_ms / FRAMES as f64
    );
    if let Some(path) = output {
        println!("annotated video written to {path}");
    }
    Ok(())
}
