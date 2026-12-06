//! Motion-JPEG in AVI (`.avi`) reader and writer, pure Rust.
//!
//! MJPEG-AVI is the most widely playable intra-only format: every frame is an independent JPEG, so
//! it can be written in real time without an inter-frame encoder and is readable by VLC, `ffmpeg`,
//! and `OpenCV` (`VideoCapture` / `VideoWriter` with fourcc `MJPG`).
//! JPEG coding uses the pure-Rust encoder/decoder of the `image` crate (`zune-jpeg` for decoding).
//!
//! Limits: AVI 1.0 (RIFF size < 4 GiB, no `AVIX` / `OpenDML` extension), first video stream only.

use std::io::{Read, Seek, SeekFrom, Write};

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageFormat};
use purevision_core::{Frame, PixelFormat, Result, Size, VisionError};
use purevision_imgproc::frame_to_rgb;

use crate::y4m::fps_to_rational;
use crate::{FrameSink, FrameSource};

const AVIF_HASINDEX: u32 = 0x10;
const AVIIF_KEYFRAME: u32 = 0x10;

fn bad(msg: impl Into<String>) -> VisionError {
    VisionError::Io(format!("avi: {}", msg.into()))
}

#[allow(clippy::needless_pass_by_value)]
fn io(e: std::io::Error) -> VisionError {
    VisionError::Io(format!("avi: {e}"))
}

/// Writes frames as Motion-JPEG into an AVI container.
///
/// Header and index are finalized by [`FrameSink::finish`] (or, ignoring errors, on drop).
///
/// ```no_run
/// use purevision_io::{FrameSink, FrameSource, MjpegAviWriter, SyntheticSource};
///
/// let mut source = SyntheticSource::new(640, 480, 30.0)?.with_max_frames(90);
/// let mut video = MjpegAviWriter::create("out.avi", 30.0, 90)?;
/// while let Some(frame) = source.next_frame()? {
///     video.write_frame(&frame)?;
/// }
/// video.finish()?;
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug)]
pub struct MjpegAviWriter<W: Write + Seek> {
    writer: W,
    fps: (u64, u64),
    quality: u8,
    state: Option<WriterState>,
    finished: bool,
    jpeg: Vec<u8>,
}

#[derive(Debug)]
struct WriterState {
    size: Size,
    /// Positions (absolute) of fields patched by `finish`.
    total_frames_pos: u64,
    suggested_buf_pos: [u64; 2],
    length_pos: u64,
    movi_size_pos: u64,
    /// Absolute position of the `movi` fourcc (index offsets are relative to it).
    movi_start: u64,
    index: Vec<(u32, u32)>,
    max_chunk: u32,
}

impl MjpegAviWriter<std::io::BufWriter<std::fs::File>> {
    /// Creates (truncates) an `.avi` file. `quality` is the JPEG quality (1-100, 85-95 typical).
    pub fn create(path: impl AsRef<std::path::Path>, fps: f64, quality: u8) -> Result<Self> {
        Self::new(
            std::io::BufWriter::new(std::fs::File::create(path).map_err(io)?),
            fps,
            quality,
        )
    }
}

impl<W: Write + Seek> MjpegAviWriter<W> {
    /// Wraps a seekable `writer` (positioned at the start of the output).
    pub fn new(writer: W, fps: f64, quality: u8) -> Result<Self> {
        if !(1..=100).contains(&quality) {
            return Err(VisionError::InvalidParameter {
                name: "quality",
                reason: "must be in 1..=100",
            });
        }
        Ok(Self {
            writer,
            fps: fps_to_rational(fps)?,
            quality,
            state: None,
            finished: false,
            jpeg: Vec::new(),
        })
    }

    fn write_headers(&mut self, size: Size) -> Result<WriterState> {
        let (w, h) = (to_u32(size.width)?, to_u32(size.height)?);
        let (rate, scale) = (to_u32(self.fps.0 as usize)?, to_u32(self.fps.1 as usize)?);
        let usec_per_frame = (1_000_000 * self.fps.1 / self.fps.0) as u32;
        let out = &mut self.writer;

        out.write_all(b"RIFF\0\0\0\0AVI ").map_err(io)?;
        // hdrl LIST: 4 (type) + avih (8 + 56) + strl LIST (8 + 4 + strh (8 + 56) + strf (8 + 40))
        out.write_all(b"LIST").map_err(io)?;
        put(out, 4 + 64 + 12 + 64 + 48)?;
        out.write_all(b"hdrlavih").map_err(io)?;
        put(out, 56)?;
        let avih = out.stream_position().map_err(io)?;
        for v in [
            usec_per_frame,
            0,
            0,
            AVIF_HASINDEX,
            0,
            0,
            1,
            0,
            w,
            h,
            0,
            0,
            0,
            0,
        ] {
            put(out, v)?;
        }

        out.write_all(b"LIST").map_err(io)?;
        put(out, 4 + 64 + 48)?;
        out.write_all(b"strlstrh").map_err(io)?;
        put(out, 56)?;
        let strh = out.stream_position().map_err(io)?;
        out.write_all(b"vidsMJPG").map_err(io)?;
        // flags, priority+language, initial frames, scale, rate, start, length, buffer, quality, sample size
        for v in [0, 0, 0, scale, rate, 0, 0, 0, u32::MAX, 0] {
            put(out, v)?;
        }
        // rcFrame: left, top, right, bottom (i16 each)
        put(out, 0)?;
        put(out, (w & 0xFFFF) | ((h & 0xFFFF) << 16))?;

        out.write_all(b"strf").map_err(io)?;
        put(out, 40)?;
        // BITMAPINFOHEADER
        for v in [40, w, h] {
            put(out, v)?;
        }
        out.write_all(&1_u16.to_le_bytes()).map_err(io)?; // planes
        out.write_all(&24_u16.to_le_bytes()).map_err(io)?; // bit count
        out.write_all(b"MJPG").map_err(io)?;
        for v in [w * h * 3, 0, 0, 0, 0] {
            put(out, v)?;
        }

        out.write_all(b"LIST").map_err(io)?;
        let movi_size_pos = out.stream_position().map_err(io)?;
        put(out, 0)?;
        let movi_start = out.stream_position().map_err(io)?;
        out.write_all(b"movi").map_err(io)?;

        Ok(WriterState {
            size,
            total_frames_pos: avih + 16,
            suggested_buf_pos: [avih + 28, strh + 36],
            length_pos: strh + 32,
            movi_size_pos,
            movi_start,
            index: Vec::new(),
            max_chunk: 0,
        })
    }
}

impl<W: Write + Seek> FrameSink for MjpegAviWriter<W> {
    fn write_frame(&mut self, frame: &Frame) -> Result<()> {
        if self.finished {
            return Err(bad("writer already finished"));
        }
        let state = match self.state.take() {
            Some(s) => s,
            None => self.write_headers(frame.size())?,
        };
        if state.size != frame.size() {
            let size = state.size;
            self.state = Some(state);
            return Err(bad(format!(
                "frame {}x{} does not match the stream {}x{}",
                frame.width(),
                frame.height(),
                size.width,
                size.height
            )));
        }
        let mut state = state;

        self.jpeg.clear();
        let mut enc = JpegEncoder::new_with_quality(&mut self.jpeg, self.quality);
        let encoded = if frame.format() == PixelFormat::Gray8 {
            let packed = frame.as_gray_view()?.to_owned_image();
            enc.encode(
                packed.as_raw_slice(),
                frame.width() as u32,
                frame.height() as u32,
                ExtendedColorType::L8,
            )
        } else {
            let rgb = frame_to_rgb(frame)?;
            enc.encode(
                rgb.as_raw_slice(),
                frame.width() as u32,
                frame.height() as u32,
                ExtendedColorType::Rgb8,
            )
        };
        encoded.map_err(|e| bad(format!("JPEG encode failed: {e}")))?;

        let pos = self.writer.stream_position().map_err(io)?;
        let len = to_u32(self.jpeg.len())?;
        self.writer.write_all(b"00dc").map_err(io)?;
        put(&mut self.writer, len)?;
        self.writer.write_all(&self.jpeg).map_err(io)?;
        if len % 2 == 1 {
            self.writer.write_all(&[0]).map_err(io)?;
        }
        state
            .index
            .push((to_u32((pos - state.movi_start) as usize)?, len));
        state.max_chunk = state.max_chunk.max(len);
        self.state = Some(state);
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let Some(state) = self.state.take() else {
            return Err(bad("no frames were written"));
        };
        let out = &mut self.writer;
        let movi_end = out.stream_position().map_err(io)?;

        out.write_all(b"idx1").map_err(io)?;
        put(out, to_u32(state.index.len() * 16)?)?;
        for &(offset, len) in &state.index {
            out.write_all(b"00dc").map_err(io)?;
            for v in [AVIIF_KEYFRAME, offset, len] {
                put(out, v)?;
            }
        }
        let end = out.stream_position().map_err(io)?;
        let frames = to_u32(state.index.len())?;

        let patches = [
            (4, to_u32((end - 8) as usize)?),
            (state.total_frames_pos, frames),
            (state.length_pos, frames),
            (state.suggested_buf_pos[0], state.max_chunk + 8),
            (state.suggested_buf_pos[1], state.max_chunk + 8),
            (
                state.movi_size_pos,
                to_u32((movi_end - state.movi_start) as usize)?,
            ),
        ];
        for (pos, value) in patches {
            out.seek(SeekFrom::Start(pos)).map_err(io)?;
            put(out, value)?;
        }
        out.seek(SeekFrom::Start(end)).map_err(io)?;
        out.flush().map_err(io)
    }
}

impl<W: Write + Seek> Drop for MjpegAviWriter<W> {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn put(out: &mut impl Write, v: u32) -> Result<()> {
    out.write_all(&v.to_le_bytes()).map_err(io)
}

fn to_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| bad("file exceeds the 4 GiB AVI 1.0 limit"))
}

/// Reads Motion-JPEG frames from an AVI file as `Rgb8` (or `Gray8` for grayscale JPEGs).
///
/// ```no_run
/// use purevision_io::{FrameSource, MjpegAviReader};
///
/// let mut video = MjpegAviReader::open("clip.avi")?;
/// println!("{}x{} @ {:.2} fps", video.size().width, video.size().height, video.frame_rate());
/// while let Some(frame) = video.next_frame()? {
///     // process frame
/// }
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug)]
pub struct MjpegAviReader<R: Read + Seek> {
    reader: R,
    size: Size,
    fps: (u64, u64),
    /// Absolute byte range of the `movi` list payload.
    movi_end: u64,
    sequence: u64,
    buf: Vec<u8>,
}

impl MjpegAviReader<std::io::BufReader<std::fs::File>> {
    /// Opens an `.avi` file.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::new(std::io::BufReader::new(
            std::fs::File::open(path).map_err(io)?,
        ))
    }
}

impl<R: Read + Seek> MjpegAviReader<R> {
    /// Parses the AVI headers from `reader` and positions it at the first frame.
    pub fn new(mut reader: R) -> Result<Self> {
        let (riff, riff_size) = read_chunk_header(&mut reader)?.ok_or_else(|| bad("empty file"))?;
        if &riff != b"RIFF" || &read_fourcc(&mut reader)? != b"AVI " {
            return Err(bad("not an AVI file"));
        }
        let file_end = 8 + u64::from(riff_size);

        let (mut size, mut fps, mut handler, mut compression) = (None, None, None, None);
        loop {
            let Some((id, len)) = read_chunk_header(&mut reader)? else {
                return Err(bad("no movi list"));
            };
            let start = reader.stream_position().map_err(io)?;
            let end = start + u64::from(len) + u64::from(len & 1);
            if end > file_end + 1 {
                return Err(bad("chunk exceeds file size"));
            }
            if &id == b"LIST" {
                let kind = read_fourcc(&mut reader)?;
                if &kind == b"movi" {
                    let (size, fps) = size.zip(fps).ok_or_else(|| bad("missing stream headers"))?;
                    let is_mjpeg = |c: Option<[u8; 4]>| {
                        c.is_some_and(|mut c| {
                            c.make_ascii_uppercase();
                            matches!(&c, b"MJPG" | b"JPEG" | b"AVRN" | b"LJPG")
                        })
                    };
                    if !(is_mjpeg(handler) || is_mjpeg(compression)) {
                        return Err(bad("video stream is not Motion-JPEG"));
                    }
                    return Ok(Self {
                        reader,
                        size,
                        fps,
                        movi_end: start + u64::from(len),
                        sequence: 0,
                        buf: Vec::new(),
                    });
                }
                if &kind == b"hdrl" || &kind == b"strl" {
                    continue; // descend: their children follow inline
                }
            } else if &id == b"avih" && len >= 40 {
                let v = read_u32s::<10>(&mut reader)?;
                size = Some(Size::new(v[8] as usize, v[9] as usize));
            } else if &id == b"strh" && len >= 32 && handler.is_none() {
                let kind = read_fourcc(&mut reader)?;
                let h = read_fourcc(&mut reader)?;
                let v = read_u32s::<6>(&mut reader)?;
                if &kind == b"vids" {
                    handler = Some(h);
                    let (scale, rate) = (u64::from(v[3]), u64::from(v[4]));
                    fps = (scale > 0 && rate > 0).then_some((rate, scale));
                }
            } else if &id == b"strf" && len >= 20 && compression.is_none() && handler.is_some() {
                let v = read_u32s::<4>(&mut reader)?;
                compression = Some(v[3].to_le_bytes());
            }
            reader.seek(SeekFrom::Start(end)).map_err(io)?;
        }
    }

    /// Nominal frame rate in frames per second.
    pub fn frame_rate(&self) -> f64 {
        self.fps.0 as f64 / self.fps.1 as f64
    }
}

impl<R: Read + Seek> FrameSource for MjpegAviReader<R> {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        loop {
            let pos = self.reader.stream_position().map_err(io)?;
            if pos + 8 > self.movi_end {
                return Ok(None);
            }
            let Some((id, len)) = read_chunk_header(&mut self.reader)? else {
                return Ok(None);
            };
            if &id == b"LIST" {
                read_fourcc(&mut self.reader)?; // `rec ` groups: descend
                continue;
            }
            let is_video = &id[..2] == b"00" && matches!(&id[2..], b"dc" | b"db");
            if !is_video || len == 0 {
                let skip = i64::from(len) + i64::from(len & 1);
                self.reader.seek(SeekFrom::Current(skip)).map_err(io)?;
                continue;
            }
            if u64::from(len) > self.movi_end - pos {
                return Err(bad("frame chunk exceeds movi list"));
            }
            // Grow only as bytes arrive, so a lying chunk size cannot force a huge allocation.
            self.buf.clear();
            let got = Read::take(&mut self.reader, u64::from(len))
                .read_to_end(&mut self.buf)
                .map_err(io)?;
            if got != len as usize {
                return Err(bad("truncated frame chunk"));
            }
            if len & 1 == 1 {
                self.reader.seek(SeekFrom::Current(1)).map_err(io)?;
            }

            let decoded = image::load_from_memory_with_format(&self.buf, ImageFormat::Jpeg)
                .map_err(|e| bad(format!("JPEG decode failed: {e}")))?;
            let ts = self.sequence * 1_000_000_000 * self.fps.1 / self.fps.0;
            let seq = self.sequence;
            self.sequence += 1;
            let (w, h) = (decoded.width() as usize, decoded.height() as usize);
            return if decoded.color().channel_count() == 1 {
                Frame::new(
                    decoded.into_luma8().into_raw(),
                    w,
                    h,
                    w,
                    PixelFormat::Gray8,
                    ts,
                    seq,
                )
            } else {
                Frame::new(
                    decoded.into_rgb8().into_raw(),
                    w,
                    h,
                    w * 3,
                    PixelFormat::Rgb8,
                    ts,
                    seq,
                )
            }
            .map(Some);
        }
    }

    fn size(&self) -> Size {
        self.size
    }

    fn pixel_format(&self) -> PixelFormat {
        PixelFormat::Rgb8
    }
}

fn read_fourcc(r: &mut impl Read) -> Result<[u8; 4]> {
    let mut b = [0; 4];
    r.read_exact(&mut b).map_err(io)?;
    Ok(b)
}

fn read_u32s<const N: usize>(r: &mut impl Read) -> Result<[u32; N]> {
    let mut out = [0; N];
    for v in &mut out {
        *v = u32::from_le_bytes(read_fourcc(r)?);
    }
    Ok(out)
}

/// Reads `(fourcc, size)`, or `None` at a clean end of file.
fn read_chunk_header(r: &mut impl Read) -> Result<Option<([u8; 4], u32)>> {
    let mut b = [0; 8];
    let mut got = 0;
    while got < 8 {
        match r.read(&mut b[got..]).map_err(io)? {
            0 if got == 0 => return Ok(None),
            0 => return Err(bad("truncated chunk header")),
            n => got += n,
        }
    }
    let (id, len) = b.split_at(4);
    Ok(Some((
        id.try_into().expect("4 bytes"),
        u32::from_le_bytes(len.try_into().expect("4 bytes")),
    )))
}
