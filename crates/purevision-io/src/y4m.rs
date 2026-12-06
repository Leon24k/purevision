//! YUV4MPEG2 (`.y4m`) raw video reader and writer.
//!
//! Y4M is uncompressed planar YUV with a one-line text header: lossless, trivially seekable, and
//! readable/writable by `ffmpeg`, `mpv`, `x264`, `rav1e`, and `OpenCV`. Supported colorspaces are
//! 8-bit 4:2:0 (`420jpeg`, `420paldv`, `420mpeg2`, `420`) and `mono`.

use std::io::{BufRead, Write};

use purevision_core::{Frame, PixelFormat, Result, Size, VisionError};
use purevision_imgproc::frame_to_nv12;

use crate::{FrameSink, FrameSource};

fn bad(msg: impl Into<String>) -> VisionError {
    VisionError::Io(format!("y4m: {}", msg.into()))
}

#[allow(clippy::needless_pass_by_value)]
fn io(e: std::io::Error) -> VisionError {
    VisionError::Io(format!("y4m: {e}"))
}

/// Reads frames from a YUV4MPEG2 stream. 4:2:0 frames are returned as `Nv12`, `mono` as `Gray8`.
///
/// ```no_run
/// use purevision_io::{FrameSource, Y4mReader};
///
/// let mut video = Y4mReader::open("clip.y4m")?;
/// while let Some(frame) = video.next_frame()? {
///     println!("frame {} at {} ns", frame.sequence(), frame.timestamp_ns());
/// }
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug)]
pub struct Y4mReader<R> {
    reader: R,
    size: Size,
    mono: bool,
    fps: (u64, u64),
    sequence: u64,
    plane: Vec<u8>,
}

impl Y4mReader<std::io::BufReader<std::fs::File>> {
    /// Opens a `.y4m` file.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::new(std::io::BufReader::new(
            std::fs::File::open(path).map_err(io)?,
        ))
    }
}

impl<R: BufRead> Y4mReader<R> {
    /// Parses the stream header from `reader`.
    pub fn new(mut reader: R) -> Result<Self> {
        let header = read_line(&mut reader)?.ok_or_else(|| bad("empty stream"))?;
        let mut tokens = header.split(' ');
        if tokens.next() != Some("YUV4MPEG2") {
            return Err(bad("missing YUV4MPEG2 signature"));
        }
        let (mut w, mut h, mut fps, mut mono) = (0, 0, (25, 1), false);
        for t in tokens.filter(|t| !t.is_empty()) {
            let (key, val) = t.split_at(1);
            match key {
                "W" => w = val.parse().map_err(|_| bad("bad width"))?,
                "H" => h = val.parse().map_err(|_| bad("bad height"))?,
                "F" => {
                    let (n, d) = val.split_once(':').ok_or_else(|| bad("bad frame rate"))?;
                    let n: u64 = n.parse().map_err(|_| bad("bad frame rate"))?;
                    let d: u64 = d.parse().map_err(|_| bad("bad frame rate"))?;
                    if n == 0 || d == 0 {
                        return Err(bad("bad frame rate"));
                    }
                    fps = (n, d);
                }
                "C" => match val {
                    "420jpeg" | "420paldv" | "420mpeg2" | "420" => mono = false,
                    "mono" => mono = true,
                    other => return Err(bad(format!("unsupported colorspace C{other}"))),
                },
                _ => {} // interlacing, aspect ratio, comments, extensions: ignored
            }
        }
        // Bound the per-frame allocation a header can request (2^26 px = 64 MP, beyond 8K).
        if w == 0 || h == 0 || w > 1 << 16 || h > 1 << 16 || w * h > 1 << 26 {
            return Err(bad(format!("invalid frame size {w}x{h}")));
        }
        Ok(Self {
            reader,
            size: Size::new(w, h),
            mono,
            fps,
            sequence: 0,
            plane: Vec::new(),
        })
    }

    /// Nominal frame rate in frames per second.
    pub fn frame_rate(&self) -> f64 {
        self.fps.0 as f64 / self.fps.1 as f64
    }
}

impl<R: BufRead> FrameSource for Y4mReader<R> {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        let Some(line) = read_line(&mut self.reader)? else {
            return Ok(None);
        };
        if !line.starts_with("FRAME") {
            return Err(bad("expected FRAME marker"));
        }
        let Size {
            width: w,
            height: h,
        } = self.size;
        let ts = self.sequence * 1_000_000_000 * self.fps.1 / self.fps.0;
        let seq = self.sequence;
        self.sequence += 1;

        if self.mono {
            let mut data = vec![0; w * h];
            self.reader.read_exact(&mut data).map_err(io)?;
            return Frame::new(data, w, h, w, PixelFormat::Gray8, ts, seq).map(Some);
        }

        // I420 (Y, U, V planes) -> NV12 (Y plane, interleaved UV plane).
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let stride = cw * 2;
        let mut data = vec![0; stride * (h + ch)];
        for row in data[..stride * h].chunks_mut(stride) {
            self.reader.read_exact(&mut row[..w]).map_err(io)?;
        }
        self.plane.resize(cw * ch * 2, 0);
        self.reader.read_exact(&mut self.plane).map_err(io)?;
        let (u, v) = self.plane.split_at(cw * ch);
        for (i, uv) in data[stride * h..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            *uv = [u[i], v[i]];
        }
        Frame::new(data, w, h, stride, PixelFormat::Nv12, ts, seq).map(Some)
    }

    fn size(&self) -> Size {
        self.size
    }

    fn pixel_format(&self) -> PixelFormat {
        if self.mono {
            PixelFormat::Gray8
        } else {
            PixelFormat::Nv12
        }
    }
}

/// Reads one `\n`-terminated ASCII line (max 4 KiB), or `None` at a clean end of stream.
fn read_line<R: BufRead>(reader: &mut R) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = std::io::Read::take(reader, 4096)
        .read_until(b'\n', &mut buf)
        .map_err(io)?;
    if n == 0 {
        return Ok(None);
    }
    if buf.pop() != Some(b'\n') {
        return Err(bad("truncated or overlong header line"));
    }
    String::from_utf8(buf)
        .map(Some)
        .map_err(|_| bad("header is not ASCII"))
}

/// Writes frames as a YUV4MPEG2 stream: `Gray8` frames as `Cmono`, everything else as `C420jpeg`.
///
/// The header (size, colorspace) is written with the first frame; later frames must match it.
///
/// ```
/// use purevision_core::{Frame, Gray8, Image};
/// use purevision_io::{FrameSink, FrameSource, Y4mReader, Y4mWriter};
///
/// let mut out = Vec::new();
/// let mut writer = Y4mWriter::new(&mut out, 30.0)?;
/// let mut img = Image::<Gray8>::new(4, 2)?;
/// img.fill(&[77]);
/// writer.write_frame(&Frame::from_u8_image(img, 0, 0))?;
/// writer.finish()?;
/// drop(writer);
///
/// let mut reader = Y4mReader::new(out.as_slice())?;
/// assert_eq!(reader.next_frame()?.unwrap().data(), &[77; 8]);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug)]
pub struct Y4mWriter<W: Write> {
    writer: W,
    fps: (u64, u64),
    header: Option<(Size, bool)>,
    plane: Vec<u8>,
}

impl Y4mWriter<std::io::BufWriter<std::fs::File>> {
    /// Creates (truncates) a `.y4m` file.
    pub fn create(path: impl AsRef<std::path::Path>, fps: f64) -> Result<Self> {
        Self::new(
            std::io::BufWriter::new(std::fs::File::create(path).map_err(io)?),
            fps,
        )
    }
}

impl<W: Write> Y4mWriter<W> {
    /// Wraps `writer`; `fps` is stored as an exact rational when it is a common rate (e.g. 29.97).
    pub fn new(writer: W, fps: f64) -> Result<Self> {
        Ok(Self {
            writer,
            fps: fps_to_rational(fps)?,
            header: None,
            plane: Vec::new(),
        })
    }
}

impl<W: Write> FrameSink for Y4mWriter<W> {
    fn write_frame(&mut self, frame: &Frame) -> Result<()> {
        let mono = frame.format() == PixelFormat::Gray8;
        match self.header {
            None => {
                let c = if mono { "mono" } else { "420jpeg" };
                let (n, d) = self.fps;
                writeln!(
                    self.writer,
                    "YUV4MPEG2 W{} H{} F{n}:{d} Ip A1:1 C{c}",
                    frame.width(),
                    frame.height()
                )
                .map_err(io)?;
                self.header = Some((frame.size(), mono));
            }
            Some((size, m)) if size != frame.size() || m != mono => {
                return Err(bad(format!(
                    "frame {}x{} ({:?}) does not match the stream ({}x{}, {})",
                    frame.width(),
                    frame.height(),
                    frame.format(),
                    size.width,
                    size.height,
                    if m { "mono" } else { "4:2:0" }
                )));
            }
            Some(_) => {}
        }

        self.writer.write_all(b"FRAME\n").map_err(io)?;
        let (w, h) = (frame.width(), frame.height());
        if mono {
            for y in 0..h {
                let start = y * frame.stride_bytes();
                self.writer
                    .write_all(&frame.data()[start..start + w])
                    .map_err(io)?;
            }
            return Ok(());
        }

        let nv12 = frame_to_nv12(frame)?;
        let (stride, raw) = (nv12.stride_bytes(), nv12.data());
        for y in 0..h {
            self.writer
                .write_all(&raw[y * stride..y * stride + w])
                .map_err(io)?;
        }
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        self.plane.clear();
        for c in 0..2 {
            for cy in 0..ch {
                let row = &raw[stride * (h + cy)..];
                self.plane.extend((0..cw).map(|cx| row[cx * 2 + c]));
            }
        }
        self.writer.write_all(&self.plane).map_err(io)
    }

    fn finish(&mut self) -> Result<()> {
        self.writer.flush().map_err(io)
    }
}

impl<W: Write> Drop for Y4mWriter<W> {
    fn drop(&mut self) {
        let _ = self.writer.flush();
    }
}

/// Converts `fps` to `num / den`, exact for integer, NTSC (`x/1.001`) and 2-decimal rates.
pub(crate) fn fps_to_rational(fps: f64) -> Result<(u64, u64)> {
    if !(fps.is_finite() && fps > 0.0 && fps < 1e6) {
        return Err(VisionError::InvalidParameter {
            name: "fps",
            reason: "must be finite and in (0, 1e6)",
        });
    }
    for den in [1_u64, 1001, 100, 1000] {
        let num = (fps * den as f64).round();
        if num >= 1.0 && (num / den as f64 - fps).abs() < 1e-9 * fps.max(1.0) {
            return Ok((num as u64, den));
        }
    }
    Ok((((fps * 1000.0).round() as u64).max(1), 1000))
}
