//! Keypoint representation for feature detectors and matchers.

use purevision_core::Point2f;

/// A detected 2D interest point (corner or blob).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyPoint {
    /// Subpixel location in image coordinates.
    pub pt: Point2f,
    /// Detector strength / cornerness response.
    pub response: f32,
    /// Estimated patch orientation in radians (`0.0` if unoriented).
    pub angle: f32,
    /// Characteristic neighborhood diameter in pixels.
    pub size: f32,
    /// Pyramid level the keypoint was detected at (`0` = full resolution).
    pub octave: u32,
}

impl KeyPoint {
    /// Creates a new keypoint with default angle and size.
    #[inline]
    pub const fn new(x: f32, y: f32, response: f32) -> Self {
        Self {
            pt: Point2f::new(x, y),
            response,
            angle: 0.0,
            size: 7.0,
            octave: 0,
        }
    }
}
