//! Cross-platform capture traits, latest-frame threaded buffering, synthetic sources,
//! and optional native camera capture for `purevision`.

#[cfg(feature = "camera")]
pub mod camera;
pub mod source;
pub mod synthetic;
pub mod threaded;

#[cfg(feature = "camera")]
pub use camera::{CameraConfig, CameraSource};
pub use source::{FrameSink, FrameSource};
pub use synthetic::SyntheticSource;
pub use threaded::LatestFrameCapture;

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use purevision_core::PixelFormat;

    use super::*;

    #[test]
    fn synthetic_source_emits_bounded_rgb_frames() {
        let mut src = SyntheticSource::new(64, 48, 30.0)
            .unwrap()
            .with_max_frames(3);
        assert_eq!(src.pixel_format(), PixelFormat::Rgb8);

        let mut count = 0;
        while let Some(frame) = src.next_frame().unwrap() {
            assert_eq!(frame.width(), 64);
            assert_eq!(frame.height(), 48);
            assert_eq!(frame.sequence(), count);
            count += 1;
        }
        assert_eq!(count, 3);
    }

    #[test]
    fn latest_frame_capture_receives_frames_cleanly() {
        let src = SyntheticSource::new(64, 48, 60.0)
            .unwrap()
            .with_max_frames(10);
        let mut cap = LatestFrameCapture::spawn(src);
        let frame = cap
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .expect("expected at least one frame");
        assert_eq!(frame.width(), 64);
        cap.stop();
    }
}
