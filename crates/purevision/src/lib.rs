//! # `purevision`
//!
//! Pure-Rust, zero-OpenCV-FFI computer vision library designed for real-time pipelines:
//! `capture → process → detect/track → output`.
//!
//! ```
//! use purevision::prelude::*;
//!
//! let mut source = SyntheticSource::new(640, 480, 30.0)?;
//! let frame = source.next_frame()?.unwrap();
//! let gray = frame_to_gray(&frame)?;
//! let edges = canny(gaussian_blur(gray.as_view(), 1.4)?.as_view(), 50.0, 150.0)?;
//! let corners = good_features_to_track(gray.as_view(), ShiTomasiParams::default())?;
//! println!("{} edge pixels, {} corners", edges.as_raw_slice().iter().filter(|&&e| e > 0).count(), corners.len());
//! # Ok::<(), VisionError>(())
//! ```
//!
//! Start with the [`guide`], then browse the [`prelude`]. The sub-crates are re-exported as
//! [`core`], [`imgproc`], [`features`], [`video`] and [`io`].

pub mod guide;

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
        BinaryDescriptor, DescriptorMatch, HogDescriptor, HogParams, HomographyEstimate, KeyPoint,
        OrbParams, RansacParams, ShiTomasiParams, compute_rbrief_descriptors,
        detect_and_compute_orb, detect_fast, extract_hog, find_homography, good_features_to_track,
        match_hamming, match_hamming_cross_check, refine_homography_lm,
    };
    pub use purevision_imgproc::{
        CameraIntrinsics, ClaheParams, Contour, Distortion, HoughLine, Interpolation,
        LetterboxInfo, MorphOp, RemapTable, TensorLayout, TensorNorm, ThresholdMode, box_blur,
        box_blur_into, build_gaussian_pyramid, build_gaussian_pyramid_into, canny, canny_into,
        clahe, clahe_into, corner_min_eigen_val, corner_min_eigen_val_into, dilate, draw_circle,
        draw_line, draw_marker, draw_pixel, draw_rect, draw_text, erode, find_contours,
        frame_to_gray, frame_to_gray_into, frame_to_rgb, frame_to_rgb_into, gaussian_blur,
        gaussian_blur_into, gray_to_tensor_f32_into, hough_lines, letterbox, letterbox_into,
        morphology, morphology_into, otsu_threshold, otsu_threshold_into, otsu_threshold_value,
        prepare_rgb_tensor_into, pyr_down, pyr_down_into, remap, remap_into, resize, resize_into,
        rgb_to_gray, rgb_to_gray_into, rgb_to_tensor_f32, rgb_to_tensor_f32_into, sobel_gradients,
        sobel_gradients_into, threshold, threshold_into, undistort, undistort_into,
        undistort_point, undistort_points, warp_affine, warp_affine_into, warp_perspective,
        warp_perspective_into,
    };
    #[cfg(feature = "camera")]
    pub use purevision_io::{CameraConfig, CameraDevice, CameraSource, list_cameras};
    pub use purevision_io::{
        FrameSink, FrameSource, LatestFrameCapture, SyntheticSource, Y4mReader, Y4mWriter,
    };
    #[cfg(feature = "mjpeg")]
    pub use purevision_io::{MjpegAviReader, MjpegAviWriter};
    pub use purevision_video::{
        BBox, BackgroundParams, BackgroundSubtractor, ByteTrack, ByteTrackParams, ByteTracker,
        Detection, FlowPoint, FpsMeter, LkParams, MultiObjectTracker, SoftNmsMethod, SortParams,
        Track, calc_optical_flow_pyr_lk, calc_optical_flow_pyr_lk_from_pyramids, class_aware_nms,
        nms, soft_nms,
    };
}
