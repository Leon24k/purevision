//! Video file I/O: transcodes between `.y4m` and Motion-JPEG `.avi`, running Canny on the way.
//!
//! ```text
//! cargo run --release --example video_io -- out.avi              # synthetic input
//! cargo run --release --example video_io -- in.y4m out.avi       # transcode
//! cargo run --release --example video_io -- in.avi out.y4m edges # Canny edges as grayscale video
//! ```

use std::path::Path;
use std::time::Instant;

use purevision::io::{
    FrameSink, FrameSource, MjpegAviReader, MjpegAviWriter, SyntheticSource, Y4mReader, Y4mWriter,
};
use purevision::prelude::*;

fn open(path: &str) -> Result<(Box<dyn FrameSource>, f64)> {
    match extension(path).as_str() {
        "y4m" => {
            let r = Y4mReader::open(path)?;
            let fps = r.frame_rate();
            Ok((Box::new(r), fps))
        }
        "avi" => {
            let r = MjpegAviReader::open(path)?;
            let fps = r.frame_rate();
            Ok((Box::new(r), fps))
        }
        _ => Err(VisionError::InvalidParameter {
            name: "input",
            reason: "must end in .y4m or .avi",
        }),
    }
}

fn create(path: &str, fps: f64) -> Result<Box<dyn FrameSink>> {
    match extension(path).as_str() {
        "y4m" => Ok(Box::new(Y4mWriter::create(path, fps)?)),
        "avi" => Ok(Box::new(MjpegAviWriter::create(path, fps, 90)?)),
        _ => Err(VisionError::InvalidParameter {
            name: "output",
            reason: "must end in .y4m or .avi",
        }),
    }
}

fn extension(path: &str) -> String {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut input, fps, output): (Box<dyn FrameSource>, f64, &str) = match args.as_slice() {
        [out] => (
            Box::new(SyntheticSource::new(320, 240, 30.0)?.with_max_frames(60)),
            30.0,
            out,
        ),
        [inp, out, ..] => {
            let (src, fps) = open(inp)?;
            (src, fps, out)
        }
        [] => {
            eprintln!("usage: video_io [input.y4m|input.avi] <output.y4m|output.avi> [edges]");
            std::process::exit(2);
        }
    };
    let edges = args.get(2).is_some_and(|a| a == "edges");
    let mut sink = create(output, fps)?;

    let start = Instant::now();
    let mut frames = 0_u64;
    while let Some(frame) = input.next_frame()? {
        if edges {
            let gray = frame_to_gray(&frame)?;
            let e = canny(gaussian_blur(gray.as_view(), 1.0)?.as_view(), 50.0, 150.0)?;
            let (w, h) = (e.width(), e.height());
            let out = Frame::new(
                e.into_vec(),
                w,
                h,
                w,
                PixelFormat::Gray8,
                0,
                frame.sequence(),
            )?;
            sink.write_frame(&out)?;
        } else {
            sink.write_frame(&frame)?;
        }
        frames += 1;
    }
    sink.finish()?;
    let secs = start.elapsed().as_secs_f64();
    println!(
        "{frames} frames -> {output} @ {fps:.3} fps in {secs:.2}s ({:.1} frames/s)",
        frames as f64 / secs
    );
    Ok(())
}
