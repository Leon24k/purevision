//! Optional cross-platform hardware camera capture powered by `nokhwa`
//! (Linux V4L2, macOS `AVFoundation`, Windows Media Foundation).
//!
//! Frames are emitted in the camera's native layout (`Yuyv`, `Nv12`, `Gray8`, `Rgb8`, `Bgr8`) with
//! zero conversion, so `frame_to_gray_into` can read luma straight out of YUV buffers. MJPEG
//! streams are decoded to `Rgb8` with the pure-Rust `zune-jpeg` decoder (via the `image` crate).

use std::cmp::Reverse;
use std::time::Instant;

use nokhwa::Camera;
use nokhwa::utils::{CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};
use purevision_core::{Frame, PixelFormat, Result, Size, VisionError};

use crate::FrameSource;

/// Every stream format [`CameraSource`] can consume.
const ALL_FORMATS: [FrameFormat; 6] = [
    FrameFormat::YUYV,
    FrameFormat::NV12,
    FrameFormat::GRAY,
    FrameFormat::RAWRGB,
    FrameFormat::RAWBGR,
    FrameFormat::MJPEG,
];

/// Hardware camera opening options.
#[derive(Debug, Clone, Copy, Default)]
pub struct CameraConfig {
    /// Zero-based OS camera index.
    pub device_index: u32,
    /// Preferred resolution. The closest supported mode is chosen, preferring higher frame rates,
    /// then uncompressed formats (no decode cost). `None` picks the camera's fastest mode.
    pub resolution: Option<Size>,
}

/// Cross-platform camera capture source implementing [`FrameSource`].
pub struct CameraSource {
    camera: Camera,
    format: CameraFormat,
    started_at: Instant,
    sequence: u64,
}

impl CameraSource {
    /// Opens a system camera using the native OS backend and starts streaming.
    pub fn open(config: CameraConfig) -> Result<Self> {
        let index = CameraIndex::Index(config.device_index);
        let requested = RequestedFormat::with_formats(
            RequestedFormatType::AbsoluteHighestFrameRate,
            &ALL_FORMATS,
        );
        let mut camera = Camera::new(index, requested).map_err(io_err)?;
        let mut chosen = None;
        if let Some(want) = config.resolution {
            let best = camera
                .compatible_camera_formats()
                .map_err(io_err)?
                .into_iter()
                .filter(|f| ALL_FORMATS.contains(&f.format()))
                .min_by_key(|f| {
                    let dw = i64::from(f.resolution().width()) - want.width as i64;
                    let dh = i64::from(f.resolution().height()) - want.height as i64;
                    let compressed = f.format() == FrameFormat::MJPEG;
                    (dw * dw + dh * dh, Reverse(f.frame_rate()), compressed)
                })
                .ok_or_else(|| VisionError::Io("camera reports no usable formats".into()))?;
            camera
                .set_camera_requset(RequestedFormat::with_formats(
                    RequestedFormatType::Exact(best),
                    &ALL_FORMATS,
                ))
                .map_err(io_err)?;
            chosen = Some(best);
        }

        camera.open_stream().map_err(io_err)?;
        // Prefer the mode we picked: nokhwa's MSMF backend misreports the frame rate on read-back.
        let format = chosen.unwrap_or_else(|| camera.camera_format());
        Ok(Self {
            camera,
            format,
            started_at: Instant::now(),
            sequence: 0,
        })
    }

    /// The negotiated camera mode (resolution, stream format, frame rate).
    pub fn camera_format(&self) -> CameraFormat {
        self.format
    }
}

impl FrameSource for CameraSource {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let buf = self.camera.frame().map_err(io_err)?;
        let ts = self.started_at.elapsed().as_nanos() as u64;
        let seq = self.sequence;
        self.sequence += 1;

        let res = buf.resolution();
        let (w, h) = (res.width() as usize, res.height() as usize);
        let raw = buf.buffer();
        let (data, format, stride) = match buf.source_frame_format() {
            FrameFormat::YUYV => (raw.to_vec(), PixelFormat::Yuyv, w.div_ceil(2) * 4),
            FrameFormat::NV12 => (raw.to_vec(), PixelFormat::Nv12, w),
            FrameFormat::GRAY => (raw.to_vec(), PixelFormat::Gray8, w),
            FrameFormat::RAWRGB => (raw.to_vec(), PixelFormat::Rgb8, w * 3),
            FrameFormat::RAWBGR => (raw.to_vec(), PixelFormat::Bgr8, w * 3),
            FrameFormat::MJPEG => {
                let rgb = image::load_from_memory_with_format(raw, image::ImageFormat::Jpeg)
                    .map_err(|e| VisionError::Io(format!("MJPEG decode failed: {e}")))?
                    .into_rgb8();
                let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                let frame = Frame::new(rgb.into_raw(), w, h, w * 3, PixelFormat::Rgb8, ts, seq)?;
                return Ok(Some(frame));
            }
        };
        Frame::new(data, w, h, stride, format, ts, seq).map(Some)
    }

    fn size(&self) -> Size {
        let r = self.format.resolution();
        Size::new(r.width() as usize, r.height() as usize)
    }

    fn pixel_format(&self) -> PixelFormat {
        match self.format.format() {
            FrameFormat::YUYV => PixelFormat::Yuyv,
            FrameFormat::NV12 => PixelFormat::Nv12,
            FrameFormat::GRAY => PixelFormat::Gray8,
            FrameFormat::RAWBGR => PixelFormat::Bgr8,
            FrameFormat::RAWRGB | FrameFormat::MJPEG => PixelFormat::Rgb8,
        }
    }
}

#[allow(clippy::needless_pass_by_value)]
fn io_err(e: nokhwa::NokhwaError) -> VisionError {
    VisionError::Io(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs real hardware: `cargo test -p purevision-io --features camera -- --ignored`
    /// (`PV_CAMERA_INDEX=<n>` selects the device, default 0).
    #[test]
    #[ignore = "requires a physical camera"]
    fn camera_smoke_test() {
        let mut cam = CameraSource::open(CameraConfig {
            device_index: std::env::var("PV_CAMERA_INDEX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            resolution: Some(Size::new(640, 480)),
        })
        .expect("open camera");
        println!("negotiated: {}", cam.camera_format());
        for _ in 0..5 {
            let frame = cam.next_frame().unwrap().expect("camera frame");
            assert_eq!(frame.size(), cam.size());
            println!(
                "frame {} {:?} {}x{}",
                frame.sequence(),
                frame.format(),
                frame.width(),
                frame.height()
            );
        }
    }
}
