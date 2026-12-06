//! Cross-platform capture traits, latest-frame threaded buffering, synthetic sources,
//! and optional native camera capture for `purevision`.

#[cfg(feature = "camera")]
pub mod camera;
pub mod source;
pub mod synthetic;
pub mod threaded;

#[cfg(feature = "camera")]
pub use camera::{
    CameraConfig, CameraDevice, CameraSource, MAX_MODE_PROBES, ensure_permission, list_cameras,
};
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

    #[test]
    fn spawn_with_reports_open_errors_and_runs_non_send_sources() {
        // `Rc` makes the source `!Send`; it must still work because it is built on the worker.
        struct NotSend(SyntheticSource, std::marker::PhantomData<std::rc::Rc<()>>);
        impl FrameSource for NotSend {
            fn next_frame(&mut self) -> purevision_core::Result<Option<purevision_core::Frame>> {
                self.0.next_frame()
            }
            fn size(&self) -> purevision_core::Size {
                self.0.size()
            }
            fn pixel_format(&self) -> PixelFormat {
                self.0.pixel_format()
            }
        }
        let err = LatestFrameCapture::spawn_with(|| -> purevision_core::Result<SyntheticSource> {
            Err(purevision_core::VisionError::Io("no such camera".into()))
        });
        assert!(err.is_err());

        let cap = LatestFrameCapture::spawn_with(|| {
            Ok(NotSend(
                SyntheticSource::new(32, 32, 60.0)?.with_max_frames(3),
                std::marker::PhantomData,
            ))
        })
        .unwrap();
        let frame = cap.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(frame.is_some());
    }
}
