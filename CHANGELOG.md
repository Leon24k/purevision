# Changelog

All notable changes to `purevision`. Versions follow [Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-06

### Added
- `purevision-core`: `Homography` (apply, compose, inverse, normalized).
- `purevision-features`: `find_homography` (Hartley-normalized DLT, adaptive deterministic RANSAC,
  least-squares refit on inliers) with `RansacParams` / `HomographyEstimate`;
  `match_hamming_cross_check` (mutual-best matching).
- `purevision-imgproc`: `warp_perspective` / `warp_perspective_into` (nearest / bilinear, any 8-bit pixel type).
- `orb_homography` example (synthetic ground truth or two image files, writes `aligned.png`).
- `.gitattributes` normalizing line endings to LF.

## [0.3.0] - 2026-12-06

### Added
- `purevision-io` (`camera` feature): `list_cameras()` / `CameraDevice` to enumerate devices,
  `ensure_permission()` (macOS camera-access prompt; called automatically), `MAX_MODE_PROBES`.
- `live_webcam` example prints the available cameras and accepts `[device_index] [max_frames]`.
- Camera smoke test honours `PV_CAMERA_INDEX`.

### Changed
- `CameraSource::open` probes ranked candidate modes and keeps the first one that actually delivers a
  frame. Cameras advertise modes they cannot stream (uncompressed HD on a shared USB 2 bus); these
  previously failed with `MF_E_HW_MFT_FAILED_START_STREAMING` on Windows.
- `CameraConfig::resolution: None` now picks the fastest, then largest mode.

### Fixed
- macOS: `CameraSource::open` failed because camera permission was never requested.

## [0.2.0] - 2026-12-06

### Added
- `purevision-imgproc`: morphology (`erode`, `dilate`, `morphology` with `MorphOp::{Erode, Dilate, Open, Close}`),
  `resize` (nearest / bilinear, any 8-bit pixel type), `frame_to_rgb` (Gray/RGB/BGR/RGBA/BGRA/YUYV/NV12),
  `build_gaussian_pyramid_into`, `pyr_down_into`, `sobel_gradients_into`.
- `purevision-features`: multi-scale ORB (`detect_and_compute_orb`, `OrbParams`), `KeyPoint::octave`.
- `purevision-video`: `calc_optical_flow_pyr_lk_from_pyramids` (reuse the previous frame's pyramid),
  `LkParams::fb_max_error` forward-backward check.
- `purevision-io`: `LatestFrameCapture::spawn_with` (opens non-`Send` sources such as cameras on the capture
  thread), `CameraConfig::resolution`, native YUYV/NV12/Gray/RGB/BGR camera frames, pure-Rust MJPEG decoding.
- `live_webcam` example, strided-ROI tests for every operator, doc tests.

### Changed
- Row-parallel (`rayon`) execution for blur, Sobel, Canny, color conversion, pyramids, morphology, resize, FAST;
  SIMD on both Gaussian passes; LK tracks points in parallel. 2-7x faster on 640x480.
- LK: coarse pyramid levels that cannot fit the window no longer fail the whole track.

### Fixed
- `CameraSource` could not be used with `LatestFrameCapture` (`nokhwa::Camera` is not `Send`).
- MJPEG camera streams failed to decode (nokhwa's decoder needs the C `mozjpeg` library).
- Out-of-bounds reads for odd-width YUYV / NV12 frames.
- Capture errors were wrapped twice (`I/O error: I/O error: ...`).

## [0.1.0] - 2026-12-04

### Added
- Workspace scaffold: `purevision-core`, `-imgproc`, `-features`, `-video`, `-io`, umbrella `purevision`.
- Stride-aware `Image` / zero-copy `ImageView`, runtime `Frame`, `BufferPool`, `image` crate interop.
- Gaussian / box blur, threshold + Otsu, Sobel, Canny, Gaussian pyramids, contours.
- FAST-9, Shi-Tomasi, rotated BRIEF + Hamming matching; pyramidal Lucas-Kanade; `FpsMeter`.
- `FrameSource` / `FrameSink`, `LatestFrameCapture`, `SyntheticSource`, optional `nokhwa` camera.
