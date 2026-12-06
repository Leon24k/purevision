//! Optional cross-platform hardware camera capture powered by `nokhwa`
//! (Linux V4L2, macOS `AVFoundation`, Windows Media Foundation).
//!
//! Frames are emitted in the camera's native layout (`Yuyv`, `Nv12`, `Gray8`, `Rgb8`, `Bgr8`) with
//! zero conversion, so `frame_to_gray_into` can read luma straight out of YUV buffers. MJPEG
//! streams are decoded to `Rgb8` with the pure-Rust `zune-jpeg` decoder (via the `image` crate).

use std::cmp::Reverse;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use nokhwa::Camera;
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
};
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

/// Maximum number of camera modes [`CameraSource::open`] tries before giving up.
pub const MAX_MODE_PROBES: usize = 6;

/// Sort key for camera modes (smaller is better).
fn mode_rank(f: &CameraFormat, want: Option<Size>) -> (i64, Reverse<u32>, Reverse<u32>, bool) {
    let (w, h) = (f.resolution().width(), f.resolution().height());
    let dist = want.map_or(0, |want| {
        let dw = i64::from(w) - want.width as i64;
        let dh = i64::from(h) - want.height as i64;
        dw * dw + dh * dh
    });
    (
        dist,
        Reverse(f.frame_rate()),
        Reverse(w * h),
        f.format() == FrameFormat::MJPEG,
    )
}

/// A camera reported by the operating system.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraDevice {
    /// Index to pass as [`CameraConfig::device_index`].
    pub index: u32,
    /// Human-readable device name (e.g. `"USB Camera"`).
    pub name: String,
    /// Backend-specific description (often the device path or symbolic link).
    pub description: String,
}

/// Lists the cameras available through the native OS backend.
///
/// Virtual cameras (OBS, screen-sharing tools) are listed too and may refuse to stream when their
/// host application is not running, so let users pick a device instead of assuming index `0`.
pub fn list_cameras() -> Result<Vec<CameraDevice>> {
    ensure_permission()?;
    Ok(nokhwa::query(ApiBackend::Auto)
        .map_err(io_err)?
        .into_iter()
        .enumerate()
        .map(|(i, info)| CameraDevice {
            index: info.index().as_index().unwrap_or(i as u32),
            name: info.human_name(),
            description: info.description().to_string(),
        })
        .collect())
}

/// Requests camera access where the OS requires it (macOS / iOS); a no-op elsewhere.
///
/// Called automatically by [`list_cameras`] and [`CameraSource::open`]. Blocks for up to 60 s
/// while the user answers the macOS permission prompt.
pub fn ensure_permission() -> Result<()> {
    if nokhwa::nokhwa_check() {
        return Ok(());
    }
    let (tx, rx) = mpsc::channel();
    nokhwa::nokhwa_initialize(move |granted| {
        let _ = tx.send(granted);
    });
    match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(true) => Ok(()),
        Ok(false) => Err(VisionError::Io("camera permission denied".into())),
        Err(_) => Err(VisionError::Io(
            "timed out waiting for camera permission".into(),
        )),
    }
}

/// Hardware camera opening options.
#[derive(Debug, Clone, Copy, Default)]
pub struct CameraConfig {
    /// OS camera index, see [`list_cameras`].
    pub device_index: u32,
    /// Preferred resolution. The closest supported mode that actually streams is chosen, preferring
    /// higher frame rates, then uncompressed formats (no decode cost). `None` picks the fastest,
    /// largest mode.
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
    ///
    /// Modes are ranked by distance to [`CameraConfig::resolution`], then frame rate, then
    /// resolution, preferring uncompressed formats. Cameras may advertise modes they cannot
    /// actually stream (e.g. uncompressed HD on a shared USB 2 bus), so up to
    /// [`MAX_MODE_PROBES`] candidates are tried until one delivers a frame.
    pub fn open(config: CameraConfig) -> Result<Self> {
        ensure_permission()?;
        let requested = RequestedFormat::with_formats(
            RequestedFormatType::AbsoluteHighestFrameRate,
            &ALL_FORMATS,
        );
        let mut camera =
            Camera::new(CameraIndex::Index(config.device_index), requested).map_err(io_err)?;

        let mut modes: Vec<CameraFormat> = camera
            .compatible_camera_formats()
            .map_err(io_err)?
            .into_iter()
            .filter(|f| ALL_FORMATS.contains(&f.format()))
            .collect();
        modes.sort_by_key(|f| mode_rank(f, config.resolution));
        modes.dedup();

        let mut errors = Vec::new();
        for mode in modes.into_iter().take(MAX_MODE_PROBES) {
            let attempt = camera
                .set_camera_requset(RequestedFormat::with_formats(
                    RequestedFormatType::Exact(mode),
                    &ALL_FORMATS,
                ))
                .and_then(|_| camera.open_stream())
                .and_then(|()| camera.frame().map(drop));
            match attempt {
                // Keep `mode`: nokhwa's MSMF backend misreports the frame rate on read-back.
                Ok(()) => {
                    return Ok(Self {
                        camera,
                        format: mode,
                        started_at: Instant::now(),
                        sequence: 0,
                    });
                }
                Err(e) => {
                    let _ = camera.stop_stream();
                    errors.push(format!("{mode}: {e}"));
                }
            }
        }
        Err(VisionError::Io(if errors.is_empty() {
            "camera reports no usable formats".into()
        } else {
            format!("no camera mode could stream: {}", errors.join("; "))
        }))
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
        for dev in list_cameras().expect("list cameras") {
            println!("camera {}: {} ({})", dev.index, dev.name, dev.description);
        }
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
