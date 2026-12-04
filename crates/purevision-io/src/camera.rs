//! Optional cross-platform hardware camera capture powered by `nokhwa`
//! (Linux V4L2, macOS AVFoundation, Windows Media Foundation).

use std::time::Instant;

use nokhwa::Camera;
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};
use purevision_core::{Frame, PixelFormat, Result, Size, VisionError};

use crate::FrameSource;

/// Hardware camera opening options.
#[derive(Debug, Clone, Copy)]
pub struct CameraConfig {
    /// Zero-based OS camera index.
    pub device_index: u32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self { device_index: 0 }
    }
}

/// Cross-platform camera capture source implementing [`FrameSource`].
pub struct CameraSource {
    camera: Camera,
    size: Size,
    started_at: Instant,
    sequence: u64,
}

impl CameraSource {
    /// Opens a system camera using the native OS backend and begins streaming RGB8 frames.
    pub fn open(config: CameraConfig) -> Result<Self> {
        let index = CameraIndex::Index(config.device_index);
        let requested =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);

        let mut camera =
            Camera::new(index, requested).map_err(|e| VisionError::Io(e.to_string()))?;
        camera
            .open_stream()
            .map_err(|e| VisionError::Io(e.to_string()))?;

        let res = camera.resolution();
        Ok(Self {
            camera,
            size: Size::new(res.width() as usize, res.height() as usize),
            started_at: Instant::now(),
            sequence: 0,
        })
    }
}

impl FrameSource for CameraSource {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let buf = self
            .camera
            .frame()
            .map_err(|e| VisionError::Io(e.to_string()))?;
        let decoded = buf
            .decode_image::<RgbFormat>()
            .map_err(|e| VisionError::Io(e.to_string()))?;
        let (w, h) = (decoded.width() as usize, decoded.height() as usize);
        let raw = decoded.into_raw();
        let seq = self.sequence;
        self.sequence += 1;
        let ts = self.started_at.elapsed().as_nanos() as u64;
        self.size = Size::new(w, h);
        let frame = Frame::new(raw, w, h, w * 3, PixelFormat::Rgb8, ts, seq)?;
        Ok(Some(frame))
    }

    fn size(&self) -> Size {
        self.size
    }

    fn pixel_format(&self) -> PixelFormat {
        PixelFormat::Rgb8
    }
}
