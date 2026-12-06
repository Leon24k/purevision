//! Backend-agnostic traits for frame producers ([`FrameSource`]) and consumers ([`FrameSink`]).

use purevision_core::{Frame, PixelFormat, Result, Size};

/// Abstraction over any frame producer (camera, video decoder, network stream, or synthetic generator).
pub trait FrameSource {
    /// Reads the next available frame, or `Ok(None)` when the stream reaches EOF.
    fn next_frame(&mut self) -> Result<Option<Frame>>;

    /// Nominal frame resolution produced by this source.
    fn size(&self) -> Size;

    /// Pixel format emitted by this source.
    fn pixel_format(&self) -> PixelFormat;
}

/// Abstraction over any frame consumer (video encoder, recorder, network publisher, or display).
pub trait FrameSink {
    /// Consumes a single processed frame.
    fn write_frame(&mut self, frame: &Frame) -> Result<()>;

    /// Flushes buffered data and finalizes the output (e.g. container indexes). Idempotent.
    ///
    /// File writers also finalize on drop, but only `finish` reports errors.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}
