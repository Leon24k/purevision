//! Error types for `purevision`.

use thiserror::Error;

use crate::PixelFormat;

/// Unified error type returned across `purevision` crates.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VisionError {
    /// Image or frame dimensions were invalid (for example zero width/height or overflow).
    #[error("invalid dimensions: {width}x{height}")]
    InvalidDimensions {
        /// Requested width in pixels.
        width: usize,
        /// Requested height in pixels.
        height: usize,
    },

    /// Stride was smaller than the minimum row width required by the pixel format.
    #[error("invalid stride {stride}: must be at least {min_stride}")]
    InvalidStride {
        /// Provided stride.
        stride: usize,
        /// Minimum valid stride.
        min_stride: usize,
    },

    /// Provided backing buffer did not contain enough elements for the requested geometry.
    #[error("buffer too small: got {actual}, need at least {expected}")]
    BufferTooSmall {
        /// Actual buffer length.
        actual: usize,
        /// Required minimum buffer length.
        expected: usize,
    },

    /// Source and destination dimensions did not match.
    #[error("dimension mismatch: expected {expected_w}x{expected_h}, got {actual_w}x{actual_h}")]
    DimensionMismatch {
        /// Expected width.
        expected_w: usize,
        /// Expected height.
        expected_h: usize,
        /// Actual width.
        actual_w: usize,
        /// Actual height.
        actual_h: usize,
    },

    /// Region of interest was outside image bounds.
    #[error("ROI ({x}, {y}, {w}x{h}) out of bounds for {img_w}x{img_h} image")]
    RoiOutOfBounds {
        /// ROI left coordinate.
        x: usize,
        /// ROI top coordinate.
        y: usize,
        /// ROI width.
        w: usize,
        /// ROI height.
        h: usize,
        /// Parent image width.
        img_w: usize,
        /// Parent image height.
        img_h: usize,
    },

    /// Pixel format did not match what an operation expected.
    #[error("unsupported or mismatched pixel format: {0:?}")]
    UnsupportedFormat(PixelFormat),

    /// An algorithm parameter was out of its valid domain.
    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable reason.
        reason: &'static str,
    },

    /// Camera, video, or other I/O error.
    #[error("I/O error: {0}")]
    Io(String),
}

/// Convenience result alias for `purevision` operations.
pub type Result<T> = std::result::Result<T, VisionError>;
