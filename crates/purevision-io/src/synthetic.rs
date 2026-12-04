//! Deterministic synthetic RGB frame generator for headless testing, examples, and benchmarks.

use purevision_core::{Frame, PixelFormat, Result, Size, VisionError};

use crate::FrameSource;

/// Generates animated RGB8 frames containing a moving textured target and bright geometric shapes.
///
/// Useful for verifying real-time pipelines, Canny/contour detection, and optical flow tracking
/// without requiring physical camera hardware.
#[derive(Debug, Clone)]
pub struct SyntheticSource {
    width: usize,
    height: usize,
    fps: f64,
    sequence: u64,
    max_frames: Option<u64>,
}

impl SyntheticSource {
    /// Creates an unbounded synthetic source at `width` x `height` and nominal `fps`.
    pub fn new(width: usize, height: usize, fps: f64) -> Result<Self> {
        if width < 16 || height < 16 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        if !fps.is_finite() || fps <= 0.0 {
            return Err(VisionError::InvalidParameter {
                name: "fps",
                reason: "must be finite and > 0.0",
            });
        }
        Ok(Self {
            width,
            height,
            fps,
            sequence: 0,
            max_frames: None,
        })
    }

    /// Limits the source to emit at most `count` frames before returning `Ok(None)`.
    #[must_use]
    pub const fn with_max_frames(mut self, count: u64) -> Self {
        self.max_frames = Some(count);
        self
    }
}

impl FrameSource for SyntheticSource {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        if let Some(limit) = self.max_frames
            && self.sequence >= limit
        {
            return Ok(None);
        }

        let seq = self.sequence;
        self.sequence += 1;

        let w = self.width;
        let h = self.height;
        let stride = w * 3;
        let mut data = vec![24_u8; stride * h];

        // Animate a textured moving square across the frame
        let t = seq as f32;
        let box_size = (w.min(h) / 5).max(24) as isize;
        let cx = ((w as f32 * 0.25) + (t * 3.0) % (w as f32 * 0.5)) as isize;
        let cy = ((h as f32 * 0.5) + (t * 0.12).sin() * (h as f32 * 0.2)) as isize;

        let x0 = (cx - box_size / 2).max(0) as usize;
        let y0 = (cy - box_size / 2).max(0) as usize;
        let x1 = (cx + box_size / 2).min(w as isize) as usize;
        let y1 = (cy + box_size / 2).min(h as isize) as usize;

        for y in y0..y1 {
            let row_start = y * stride;
            for x in x0..x1 {
                let lx = (x - x0) as i32;
                let ly = (y - y0) as i32;
                // Checkerboard texture inside the moving box for strong corners & optical flow
                let checker = ((lx / 8) + (ly / 8)) % 2 == 0;
                let (r, g, b) = if checker {
                    (235_u8, 220_u8, 190_u8)
                } else {
                    (65_u8, 130_u8, 210_u8)
                };
                let idx = row_start + x * 3;
                data[idx] = r;
                data[idx + 1] = g;
                data[idx + 2] = b;
            }
        }

        let timestamp_ns = ((seq as f64) * (1e9 / self.fps)) as u64;
        let frame = Frame::new(data, w, h, stride, PixelFormat::Rgb8, timestamp_ns, seq)?;
        Ok(Some(frame))
    }

    fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    fn pixel_format(&self) -> PixelFormat {
        PixelFormat::Rgb8
    }
}
