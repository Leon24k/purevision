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
        Bgr8, Bgra8, BufferPool, Frame, Gray8, GrayF32, Homography, Image, ImageView, ImageViewMut,
        Pixel, PixelFormat, Point2f, Point2i, Rect, Result, Rgb8, Rgba8, Size, VisionError,
    };
    pub use purevision_features::{
        BinaryDescriptor, DescriptorMatch, HomographyEstimate, KeyPoint, OrbParams, RansacParams,
        ShiTomasiParams, compute_rbrief_descriptors, detect_and_compute_orb, detect_fast,
        find_homography, good_features_to_track, match_hamming, match_hamming_cross_check,
    };
    pub use purevision_imgproc::{
        Contour, Interpolation, MorphOp, ThresholdMode, box_blur, box_blur_into,
        build_gaussian_pyramid, build_gaussian_pyramid_into, canny, canny_into, dilate, erode,
        find_contours, frame_to_gray, frame_to_gray_into, frame_to_rgb, frame_to_rgb_into,
        gaussian_blur, gaussian_blur_into, morphology, morphology_into, otsu_threshold,
        otsu_threshold_into, otsu_threshold_value, pyr_down, pyr_down_into, resize, resize_into,
        rgb_to_gray, rgb_to_gray_into, sobel_gradients, sobel_gradients_into, threshold,
        threshold_into, warp_perspective, warp_perspective_into,
    };
    #[cfg(feature = "camera")]
    pub use purevision_io::{CameraConfig, CameraDevice, CameraSource, list_cameras};
    pub use purevision_io::{
        FrameSink, FrameSource, LatestFrameCapture, SyntheticSource, Y4mReader, Y4mWriter,
    };
    #[cfg(feature = "mjpeg")]
    pub use purevision_io::{MjpegAviReader, MjpegAviWriter};
    pub use purevision_video::{
        BBox, BackgroundParams, BackgroundSubtractor, FlowPoint, FpsMeter, LkParams,
        MultiObjectTracker, SortParams, Track, calc_optical_flow_pyr_lk,
        calc_optical_flow_pyr_lk_from_pyramids,
    };
}
