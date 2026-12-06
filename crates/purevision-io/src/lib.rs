//! Cross-platform capture traits, latest-frame threaded buffering, synthetic sources,
//! video files (Y4M, Motion-JPEG AVI), and optional native camera capture for `purevision`.

#[cfg(feature = "mjpeg")]
pub mod avi;
#[cfg(feature = "camera")]
pub mod camera;
pub mod source;
pub mod synthetic;
pub mod threaded;
pub mod y4m;

#[cfg(feature = "mjpeg")]
pub use avi::{MjpegAviReader, MjpegAviWriter};

#[cfg(feature = "camera")]
pub use camera::{
    CameraConfig, CameraDevice, CameraSource, MAX_MODE_PROBES, ensure_permission, list_cameras,
};
pub use source::{FrameSink, FrameSource};
pub use synthetic::SyntheticSource;
pub use threaded::LatestFrameCapture;
pub use y4m::{Y4mReader, Y4mWriter};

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

    fn gray_frame(w: usize, h: usize, seq: u64) -> purevision_core::Frame {
        let data = (0..w * h)
            .map(|i| ((i * 7 + seq as usize * 13) % 251) as u8)
            .collect();
        purevision_core::Frame::new(data, w, h, w, PixelFormat::Gray8, 0, seq).unwrap()
    }

    /// Mean absolute per-channel difference between two frames converted to RGB.
    fn rgb_mae(a: &purevision_core::Frame, b: &purevision_core::Frame) -> f64 {
        let (a, b) = (
            purevision_imgproc::frame_to_rgb(a).unwrap(),
            purevision_imgproc::frame_to_rgb(b).unwrap(),
        );
        let (a, b) = (a.as_raw_slice(), b.as_raw_slice());
        assert_eq!(a.len(), b.len());
        let sum: u64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| u64::from(x.abs_diff(y)))
            .sum();
        sum as f64 / a.len() as f64
    }

    #[test]
    fn y4m_mono_roundtrip_is_lossless_including_odd_sizes() {
        let mut bytes = Vec::new();
        let frames: Vec<_> = (0..3).map(|i| gray_frame(33, 17, i)).collect();
        {
            let mut w = Y4mWriter::new(&mut bytes, 30_000.0 / 1001.0).unwrap();
            for f in &frames {
                w.write_frame(f).unwrap();
            }
            w.finish().unwrap();
        }
        assert!(bytes.starts_with(b"YUV4MPEG2 W33 H17 F30000:1001 "));

        let mut r = Y4mReader::new(bytes.as_slice()).unwrap();
        assert_eq!(r.size(), purevision_core::Size::new(33, 17));
        assert!((r.frame_rate() - 30_000.0 / 1001.0).abs() < 1e-9);
        for f in &frames {
            let got = r.next_frame().unwrap().unwrap();
            assert_eq!(got.format(), PixelFormat::Gray8);
            assert_eq!(got.data(), f.data());
        }
        assert!(r.next_frame().unwrap().is_none());
    }

    #[test]
    fn y4m_color_roundtrip_is_close_and_timestamps_follow_fps() {
        let mut src = SyntheticSource::new(65, 47, 25.0)
            .unwrap()
            .with_max_frames(4);
        let mut frames = Vec::new();
        let mut bytes = Vec::new();
        {
            let mut w = Y4mWriter::new(&mut bytes, 25.0).unwrap();
            while let Some(f) = src.next_frame().unwrap() {
                w.write_frame(&f).unwrap();
                frames.push(f);
            }
            assert!(
                w.write_frame(&gray_frame(65, 47, 0)).is_err(),
                "mono into 4:2:0 stream"
            );
        }
        let mut r = Y4mReader::new(bytes.as_slice()).unwrap();
        for (i, f) in frames.iter().enumerate() {
            let got = r.next_frame().unwrap().unwrap();
            assert_eq!(got.format(), PixelFormat::Nv12);
            assert_eq!(got.sequence(), i as u64);
            assert_eq!(got.timestamp_ns(), i as u64 * 40_000_000);
            let mae = rgb_mae(f, &got);
            assert!(mae < 4.0, "frame {i}: mean abs error {mae}");
        }
        assert!(r.next_frame().unwrap().is_none());
    }

    #[test]
    fn y4m_rejects_malformed_input() {
        assert!(Y4mReader::new(&b"P5 1 1 255\n"[..]).is_err());
        assert!(Y4mReader::new(&b"YUV4MPEG2 W0 H2 F30:1\n"[..]).is_err());
        assert!(Y4mReader::new(&b"YUV4MPEG2 W4 H2 F30:1 C444\n"[..]).is_err());
        // Huge declared size must be rejected before allocating a frame.
        assert!(Y4mReader::new(&b"YUV4MPEG2 W65536 H65536 F30:1\n"[..]).is_err());
        // Header ok, frame payload truncated.
        let mut r = Y4mReader::new(&b"YUV4MPEG2 W4 H2 F30:1 Cmono\nFRAME\n\x01\x02"[..]).unwrap();
        assert!(r.next_frame().is_err());
        assert!(Y4mWriter::new(Vec::new(), 0.0).is_err());
    }

    #[cfg(feature = "mjpeg")]
    #[test]
    fn mjpeg_avi_roundtrip_color_and_gray() {
        use std::io::Cursor;

        let mut src = SyntheticSource::new(96, 64, 30.0)
            .unwrap()
            .with_max_frames(5);
        let mut frames = Vec::new();
        let mut bytes = Vec::new();
        {
            let mut w = MjpegAviWriter::new(Cursor::new(&mut bytes), 30.0, 95).unwrap();
            while let Some(f) = src.next_frame().unwrap() {
                w.write_frame(&f).unwrap();
                frames.push(f);
            }
            assert!(
                w.write_frame(&gray_frame(10, 10, 0)).is_err(),
                "size mismatch"
            );
            w.finish().unwrap();
            assert!(w.write_frame(&frames[0]).is_err(), "write after finish");
        }
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize,
            bytes.len() - 8
        );

        let mut r = MjpegAviReader::new(Cursor::new(&bytes)).unwrap();
        assert_eq!(r.size(), purevision_core::Size::new(96, 64));
        assert!((r.frame_rate() - 30.0).abs() < 1e-9);
        for (i, f) in frames.iter().enumerate() {
            let got = r.next_frame().unwrap().unwrap();
            assert_eq!(got.format(), PixelFormat::Rgb8);
            assert_eq!(got.timestamp_ns(), i as u64 * 1_000_000_000 / 30);
            let mae = rgb_mae(f, &got);
            assert!(mae < 4.0, "frame {i}: mean abs error {mae}");
        }
        assert!(r.next_frame().unwrap().is_none());

        // Grayscale frames stay single-channel; dropping the writer finalizes the file.
        let mut bytes = Vec::new();
        {
            let mut w = MjpegAviWriter::new(Cursor::new(&mut bytes), 10.0, 90).unwrap();
            w.write_frame(&gray_frame(31, 9, 0)).unwrap();
        }
        let mut r = MjpegAviReader::new(Cursor::new(&bytes)).unwrap();
        let got = r.next_frame().unwrap().unwrap();
        assert_eq!(
            (got.format(), got.width(), got.height()),
            (PixelFormat::Gray8, 31, 9)
        );
        assert!(r.next_frame().unwrap().is_none());
    }

    #[cfg(feature = "mjpeg")]
    #[test]
    fn mjpeg_avi_rejects_malformed_input() {
        use std::io::Cursor;

        assert!(MjpegAviReader::new(Cursor::new(b"")).is_err());
        assert!(MjpegAviReader::new(Cursor::new(b"RIFF\x04\0\0\0WAVE")).is_err());
        assert!(MjpegAviWriter::new(Cursor::new(Vec::new()), 30.0, 0).is_err());

        let mut bytes = Vec::new();
        {
            let mut w = MjpegAviWriter::new(Cursor::new(&mut bytes), 30.0, 80).unwrap();
            w.write_frame(&gray_frame(16, 16, 0)).unwrap();
        }
        // Truncated inside the first frame chunk.
        let movi = bytes.windows(4).position(|w| w == b"movi").unwrap();
        let mut r = MjpegAviReader::new(Cursor::new(&bytes[..movi + 20])).unwrap();
        assert!(r.next_frame().is_err());
        // Truncated inside the headers.
        assert!(MjpegAviReader::new(Cursor::new(&bytes[..100])).is_err());
        // Corrupt JPEG payload: headers parse, decoding fails cleanly.
        for b in &mut bytes[movi + 12..movi + 40] {
            *b = 0xAB;
        }
        let mut r = MjpegAviReader::new(Cursor::new(&bytes)).unwrap();
        assert!(r.next_frame().is_err());
    }

    /// Reads up to 10 frames, stopping at the first error or end of stream.
    fn drain_frames(mut src: impl FrameSource) {
        for _ in 0..10 {
            if !matches!(src.next_frame(), Ok(Some(_))) {
                break;
            }
        }
    }

    /// Flips random bytes of valid files: parsers must return errors, never panic or hang.
    #[test]
    fn video_parsers_survive_corrupted_input() {
        let mut y4m = Vec::new();
        #[cfg_attr(not(feature = "mjpeg"), allow(unused_mut))]
        let mut avi = Vec::new();
        {
            let mut src = SyntheticSource::new(24, 16, 30.0)
                .unwrap()
                .with_max_frames(3);
            let mut wy = Y4mWriter::new(&mut y4m, 30.0).unwrap();
            #[cfg(feature = "mjpeg")]
            let mut wa = MjpegAviWriter::new(std::io::Cursor::new(&mut avi), 30.0, 75).unwrap();
            while let Some(f) = src.next_frame().unwrap() {
                wy.write_frame(&f).unwrap();
                #[cfg(feature = "mjpeg")]
                wa.write_frame(&f).unwrap();
            }
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..2000 {
            let use_avi = round % 2 == 1 && !avi.is_empty();
            let mut data = if use_avi { avi.clone() } else { y4m.clone() };
            for _ in 0..=next() % 8 {
                let i = (next() % data.len() as u64) as usize;
                data[i] = next() as u8;
            }
            if next() % 4 == 0 {
                let cut = (next() % data.len() as u64) as usize;
                data.drain(cut..);
            }
            if !use_avi && let Ok(r) = Y4mReader::new(data.as_slice()) {
                drain_frames(r);
            }
            #[cfg(feature = "mjpeg")]
            if use_avi && let Ok(r) = MjpegAviReader::new(std::io::Cursor::new(&data)) {
                drain_frames(r);
            }
        }
    }
}
