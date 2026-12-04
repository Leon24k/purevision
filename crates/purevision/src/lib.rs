//! # `purevision`
//!
//! Pure-Rust, zero-OpenCV-FFI computer vision library designed for real-time pipelines:
//! `capture → process → detect/track → output`.

pub use purevision_core as core;
pub use purevision_features as features;
pub use purevision_imgproc as imgproc;
pub use purevision_io as io;
pub use purevision_video as video;

/// Convenient re-exports of the most commonly used `purevision` types and functions.
pub mod prelude {
    pub use purevision_core::{
        Bgr8, Bgra8, BufferPool, Frame, Gray8, GrayF32, Image, ImageView, ImageViewMut, Pixel,
        PixelFormat, Point2f, Point2i, Rect, Result, Rgb8, Rgba8, Size, VisionError,
    };
    pub use purevision_features::{
        BinaryDescriptor, DescriptorMatch, KeyPoint, ShiTomasiParams, compute_rbrief_descriptors,
        detect_fast, good_features_to_track, match_hamming,
    };
    pub use purevision_imgproc::{
        Contour, ThresholdMode, box_blur, box_blur_into, build_gaussian_pyramid, canny, canny_into,
        find_contours, frame_to_gray, frame_to_gray_into, gaussian_blur, gaussian_blur_into,
        otsu_threshold_into, otsu_threshold_value, pyr_down, rgb_to_gray, rgb_to_gray_into,
        sobel_gradients, threshold, threshold_into,
    };
    #[cfg(feature = "camera")]
    pub use purevision_io::{CameraConfig, CameraSource};
    pub use purevision_io::{FrameSink, FrameSource, LatestFrameCapture, SyntheticSource};
    pub use purevision_video::{FlowPoint, FpsMeter, LkParams, calc_optical_flow_pyr_lk};
}
