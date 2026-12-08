//! Renders the README demo: a 2x2 mosaic of one synthetic scene seen through four pipelines.
//!
//! ```text
//! input                      | Canny edges
//! Lucas-Kanade point trails  | background subtraction + SORT track boxes
//! ```
//!
//! ```text
//! cargo run --release --example demo_reel -- demo.avi
//! ```

use std::collections::VecDeque;

use purevision::io::MjpegAviWriter;
use purevision::prelude::*;

const W: usize = 320;
const H: usize = 240;
const WARMUP: usize = 12; // empty frames that let the background model settle (not written)
const FRAMES: usize = 180;
const TRAIL: usize = 14;

const PALETTE: [[u8; 3]; 6] = [
    [240, 80, 80],
    [70, 210, 100],
    [90, 140, 255],
    [250, 200, 50],
    [210, 100, 230],
    [50, 215, 215],
];

/// Static textured backdrop plus bouncing patterned squares.
struct Scene {
    backdrop: Vec<u8>,
    objects: Vec<(f32, f32, f32, f32, usize)>, // x, y, vx, vy, size
}

impl Scene {
    fn new() -> Self {
        let mut backdrop = vec![0_u8; W * H];
        for y in 0..H {
            for x in 0..W {
                backdrop[y * W + x] = (40 + x * 30 / W + y * 30 / H) as u8;
            }
        }
        let mut state = 11_u32;
        let mut rand = |m: usize| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as usize % m
        };
        for _ in 0..14 {
            let (x, y, w, h, v) = (
                rand(W),
                rand(H),
                10 + rand(40),
                10 + rand(30),
                30 + rand(70),
            );
            for yy in y..(y + h).min(H) {
                backdrop[yy * W..][x..(x + w).min(W)].fill(v as u8);
            }
        }
        Self {
            backdrop,
            objects: vec![
                (20.0, 30.0, 2.1, 1.2, 34),
                (250.0, 50.0, -1.7, 1.5, 26),
                (150.0, 180.0, 1.3, -1.6, 40),
                (60.0, 150.0, 1.9, 0.4, 22),
            ],
        }
    }

    fn render(&mut self, t: usize, img: &mut Image<Gray8>) {
        for y in 0..H {
            img.row_mut(y)
                .copy_from_slice(&self.backdrop[y * W..(y + 1) * W]);
        }
        if t < WARMUP {
            return;
        }
        for o in &mut self.objects {
            let (x, y, size) = (o.0 as usize, o.1 as usize, o.4);
            for row in 0..size {
                img.row_mut(y + row)[x..x + size].fill(225);
            }
            // Off-center dark inset: gives the square corners that are not symmetric.
            for row in size / 5..size / 2 {
                img.row_mut(y + row)[x + size / 5..x + size * 2 / 3].fill(120);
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

/// One `W` x `H` panel of the `2W` x `2H` RGB mosaic.
struct Panel<'a> {
    rgb: &'a mut [u8],
    ox: usize,
    oy: usize,
}

impl Panel<'_> {
    fn put(&mut self, x: f32, y: f32, color: [u8; 3]) {
        if x >= 0.0 && y >= 0.0 && (x as usize) < W && (y as usize) < H {
            let i = ((self.oy + y as usize) * 2 * W + self.ox + x as usize) * 3;
            self.rgb[i..i + 3].copy_from_slice(&color);
        }
    }

    /// Fills the panel from a gray image, scaled by `gain` and tinted.
    fn fill(&mut self, gray: &Image<Gray8>, gain: f32, tint: [f32; 3]) {
        for y in 0..H {
            for (x, &g) in gray.row(y).iter().enumerate() {
                let v = f32::from(g) * gain;
                self.put(x as f32, y as f32, tint.map(|t| (v * t).min(255.0) as u8));
            }
        }
    }

    fn line(&mut self, a: Point2f, b: Point2f, color: [u8; 3]) {
        let steps = (a.distance(b).ceil() as usize).max(1);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            self.put(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, color);
        }
    }

    fn rect(&mut self, b: BBox, color: [u8; 3]) {
        let (x0, y0, x1, y1) = (b.x, b.y, b.x + b.width, b.y + b.height);
        let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|(x, y)| Point2f::new(x, y));
        for i in 0..4 {
            self.line(corners[i], corners[(i + 1) % 4], color);
        }
    }
}

fn panel(rgb: &mut [u8], ox: usize, oy: usize) -> Panel<'_> {
    Panel { rgb, ox, oy }
}

#[allow(clippy::too_many_lines)] // one linear script
fn main() -> Result<()> {
    let Some(output) = std::env::args().nth(1) else {
        eprintln!("usage: demo_reel <out.avi>");
        std::process::exit(2);
    };
    let mut video = MjpegAviWriter::create(&output, 30.0, 92)?;

    let mut scene = Scene::new();
    let mut frame = Image::<Gray8>::new(W, H)?;
    let mut blurred = Image::<Gray8>::new(W, H)?;
    let mut edges = Image::<Gray8>::new(W, H)?;
    let mut mask = Image::<Gray8>::new(W, H)?;
    let mut clean = Image::<Gray8>::new(W, H)?;

    let mut bg = BackgroundSubtractor::new(BackgroundParams::default())?;
    let mut tracker = MultiObjectTracker::new(SortParams::default())?;
    let lk = LkParams {
        fb_max_error: Some(1.0),
        ..LkParams::default()
    };
    let (mut prev_pyr, mut next_pyr) = (Vec::new(), Vec::new());
    let mut trails: Vec<VecDeque<Point2f>> = Vec::new();

    for t in 0..WARMUP + FRAMES {
        scene.render(t, &mut frame);

        // Edges.
        gaussian_blur_into(frame.as_view(), &mut blurred, 1.0)?;
        canny_into(blurred.as_view(), &mut edges, 30.0, 80.0)?;

        // Detection + tracking.
        bg.apply(frame.as_view(), &mut mask)?;
        morphology_into(mask.as_view(), &mut clean, MorphOp::Open, 1)?;
        let detections: Vec<BBox> = find_contours(clean.as_view())?
            .into_iter()
            .filter(|c| c.bounding_box.area() >= 60)
            .map(|c| BBox::from(c.bounding_box))
            .collect();
        let tracks = tracker.update(&detections);

        // Sparse optical flow: follow corners, re-seed when too few survive.
        build_gaussian_pyramid_into(frame.as_view(), lk.pyramid_levels, &mut next_pyr)?;
        if !prev_pyr.is_empty() && !trails.is_empty() {
            let pts: Vec<Point2f> = trails.iter().map(|tr| tr[tr.len() - 1]).collect();
            let flow = calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, &pts, lk)?;
            let mut kept = Vec::with_capacity(trails.len());
            for (mut trail, fp) in trails.drain(..).zip(flow) {
                if fp.status {
                    trail.push_back(fp.next);
                    if trail.len() > TRAIL {
                        trail.pop_front();
                    }
                    kept.push(trail);
                }
            }
            trails = kept;
        }
        std::mem::swap(&mut prev_pyr, &mut next_pyr);
        if trails.len() < 30 && t >= WARMUP {
            let params = ShiTomasiParams {
                max_corners: 60,
                quality_level: 0.03,
                min_distance: 8.0,
                block_radius: 1,
            };
            trails = good_features_to_track(frame.as_view(), params)?
                .into_iter()
                .map(|kp| VecDeque::from([kp.pt]))
                .collect();
        }

        if t < WARMUP {
            continue;
        }
        let mut rgb = vec![0_u8; 2 * W * 2 * H * 3];
        panel(&mut rgb, 0, 0).fill(&frame, 1.0, [1.0; 3]);
        panel(&mut rgb, W, 0).fill(&edges, 1.0, [0.35, 1.0, 0.85]);

        let mut p = panel(&mut rgb, 0, H);
        p.fill(&frame, 0.45, [1.0; 3]);
        for trail in &trails {
            for (a, b) in trail.iter().zip(trail.iter().skip(1)) {
                p.line(*a, *b, [255, 150, 40]);
            }
            let head = trail[trail.len() - 1];
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                p.put(head.x + dx, head.y + dy, [255, 240, 120]);
            }
        }

        let mut p = panel(&mut rgb, W, H);
        p.fill(&frame, 0.35, [1.0; 3]);
        for y in 0..H {
            for (x, &m) in clean.row(y).iter().enumerate() {
                if m != 0 {
                    p.put(x as f32, y as f32, [120, 120, 130]);
                }
            }
        }
        for tr in &tracks {
            let color = PALETTE[(tr.id as usize - 1) % PALETTE.len()];
            for pad in [2.0, 3.0] {
                let b = tr.bbox;
                p.rect(
                    BBox::new(
                        b.x - pad,
                        b.y - pad,
                        b.width + 2.0 * pad,
                        b.height + 2.0 * pad,
                    ),
                    color,
                );
            }
        }

        video.write_frame(&Frame::new(
            rgb,
            2 * W,
            2 * H,
            2 * W * 3,
            PixelFormat::Rgb8,
            0,
            (t - WARMUP) as u64,
        )?)?;
    }
    video.finish()?;
    println!("wrote {output} ({FRAMES} frames, {}x{})", 2 * W, 2 * H);
    Ok(())
}
