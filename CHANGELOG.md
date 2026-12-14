# Changelog

All notable changes to `purevision`. Versions follow [Semantic Versioning](https://semver.org/).

## [1.3.0](https://github.com/Leon24k/purevision/compare/v1.2.0...v1.3.0) (2026-12-14)


### Features

* export the ML pipeline API in the prelude and add the ml_pipeline example ([c78d0a1](https://github.com/Leon24k/purevision/commit/c78d0a16502b13712023fb99aacab471062cc6e0))
* **features:** HOG descriptor and Levenberg-Marquardt homography refinement ([eb8c834](https://github.com/Leon24k/purevision/commit/eb8c83444be901e237e946e7b4aa7d4555f35b8c))
* **imgproc:** letterbox and tensor preprocessing, lens undistortion, CLAHE ([e783fd5](https://github.com/Leon24k/purevision/commit/e783fd56f02f593e0a149d3a8ed7b9c8fa44e384))
* ML pipeline bridge and automated releases ([d159105](https://github.com/Leon24k/purevision/commit/d1591058cfea0d6c30c38be762388bc1e8b306b6))
* **video:** NMS, soft-NMS and two-stage ByteTrack tracker ([75f3333](https://github.com/Leon24k/purevision/commit/75f3333ee762407d9eb46ba5d18b86999e6f596b))

## [1.2.0] - 2026-12-14

### Added
- `draw` module: `draw_line`, `draw_rect`, `draw_circle`, `draw_marker`, `draw_pixel` and
  `draw_text` (built-in 3x5 bitmap font) for any 8-bit image. Everything clips, and non-finite or
  huge coordinates are safe.
- `hough_lines`: standard Hough transform, same `(rho, theta)` convention as OpenCV. On the
  benchmark scene it returns the same lines as `cv2.HoughLines`
  at the same speed.
- `warp_affine` / `warp_affine_into`, `Homography::from_affine` and `Homography::rotation`.
- Guide section on lines and overlays; `track_objects` labels each box with its track id.
- `camera_check` example: runs every pipeline on live webcam frames without a window.

## [1.1.0] - 2026-12-14

Performance release: on the benchmark machine every compared operator is now within 1.1x of OpenCV 5
or faster, except Gaussian blur (1.3x) and perspective warp (1.7x). See the README table.

### Added
- `simd` feature (default on): AVX2 / AVX-512 versions of the hot loops are selected at run time on
  x86-64 through `pulp`. The crates still contain no `unsafe` code. Disable it with
  `default-features = false` to drop the dependency.
- `corner_min_eigen_val` / `corner_min_eigen_val_into`: Shi-Tomasi corner strength map.
- README: logo, demo animation, badges and an operator overview; `demo_reel` example renders the demo.

### Changed
- Gaussian blur, morphology and the corner map filter in cache-sized row bands instead of a
  full-image temporary; Gaussian blur stays in 16-bit lanes.
- `good_features_to_track` uses separable window sums (about 5x faster).
- FAST rejects non-corners with a vectorized opposite-pair test and scores bands independently.
- ORB ranks only the `2 * quota` strongest FAST corners of each level by Harris response (like
  OpenCV), so the selected keypoints can differ from 1.0.
- `resize`: exact 2x bilinear downscale is a 2x2 average; other scales reuse horizontally blended rows.
- `warp_perspective` computes source coordinates in `f32` (accurate to about 1e-4 px).
- `rgb_to_gray` and friends, `pyr_down`, descriptor matching and background subtraction use the
  dispatched code paths.
- Outputs of blur, resize and warp can differ from 1.0 by one grey level.
- Benchmark harness: preallocated outputs on both sides, best of several runs.

## [1.0.1] - 2026-12-08

### Changed
- Bilinear `resize` and `warp_perspective` blend in Q11 fixed point instead of `f32`, and the warp
  computes a row of source coordinates before sampling: about 25% faster each. Outputs can differ
  from 1.0.0 by one grey level.

### Fixed
- Guide: the ORB + homography example used a checkerboard scene, whose corners match themselves
  after a half turn, so RANSAC could settle on a rotated model. It now uses an asymmetric scene.

## [1.0.0] - 2026-12-07

First stable release: the public API follows Semantic Versioning from here on.

### Added
- `purevision::guide`: a doc-tested user guide (images and views, zero-allocation loops, ORB +
  homography, optical flow, background subtraction + SORT, video files, cameras, performance).
- Crate-level quickstart example and README sections on installation, feature flags and stability policy.

## [0.9.0] - 2026-12-06

### Added
- Allocating forms `bgr_to_gray`, `rgba_to_gray`, `bgra_to_gray` and `otsu_threshold` (every `*_into`
  operator now has one).
- `LICENSE-MIT` / `LICENSE-APACHE`; crates point at the workspace README; docs.rs builds `purevision-io`
  with `mjpeg`.
- CI runs the examples headless on Linux, macOS and Windows; `orb_homography` and `track_objects` exit
  non-zero when their results are wrong.

### Removed
- **Breaking:** the `simd` feature, the public `purevision_imgproc::simd` module and the `pulp`
  dependency. The hot paths are fixed-point loops that auto-vectorize; the f32 helpers were unused.

## [0.8.0] - 2026-12-06

### Added
- OpenCV comparison harness: `bench_compare` example + `benches/opencv_compare.py` (timings on identical
  input plus Canny/Gaussian accuracy checks). Results table in the README.

### Changed (performance, 640x480, 12 threads)
- Row-parallel operators now split work into row bands instead of one Rayon task per row; per-row tasks
  were slower than single-threaded (e.g. ORB 109 ms -> 5.1 ms, resize 0.95 -> 0.10 ms, FAST 7.1 -> 0.48 ms).
- `find_contours`: run-length union-find labeling instead of per-pixel BFS (10.8 -> 0.25 ms).
- `pyr_down`: 16-bit fixed point, vertical-first (1.1 -> 0.05 ms).
- `gaussian_blur`: Q8 fixed point like OpenCV's 8-bit path (0.55 -> 0.28 ms).
- `canny`: fused integer pipeline (squared L2 magnitude, integer direction test, no stored gradients)
  (1.6 -> 0.76 ms); `sobel_gradients` vectorized interior (0.85 -> 0.68 ms).

### Fixed
- `find_contours`: Moore tracing now uses Jacob's stopping criterion, so boundaries that revisit their
  start pixel are no longer cut short.
- `canny`: non-maximum suppression is strict on one side (OpenCV semantics), so plateaus give one-pixel-wide
  edges. Output matches OpenCV on 99.99% of pixels.

## [0.7.0] - 2026-12-06

### Added
- Robustness test sweep (`tests/edge_cases.rs`): every public operator on 1x1, single-row/column, odd
  sizes and strided ROI views, degenerate homography inputs, every frame format at odd sizes, tiny
  frames and invalid boxes for tracking. No panics found.
- Mutation fuzz test for the Y4M and MJPEG-AVI parsers (2000 corrupted/truncated files).
- CI job verifying the MSRV (Rust 1.88).

### Changed
- **Breaking:** `VisionError`, `PixelFormat`, `MorphOp`, `ThresholdMode` and `Interpolation` are
  `#[non_exhaustive]`, so future variants are not breaking changes. Add a wildcard arm to matches.
- Workspace uses dependency resolver 3 (MSRV-aware dependency selection).
- `Image::fill` documents its panic condition.

## [0.6.0] - 2026-12-06

### Added
- `purevision-video`: `BackgroundSubtractor` / `BackgroundParams` (adaptive per-pixel Gaussian, selective
  update so stopped objects fade in slowly), `MultiObjectTracker` / `SortParams` / `Track` / `BBox`
  (SORT: constant-velocity Kalman per box coordinate, `IoU` cost, optimal Hungarian assignment,
  `max_age` coasting through occlusions, tracks confirmed once after `min_hits`).
- `track_objects` example: background subtraction -> opening -> contours -> SORT, optional annotated `.avi`.
- Benchmarks for background subtraction and SORT updates.

### Fixed
- `purevision-io`: video headers can no longer request unbounded allocations (Y4M size cap, AVI chunks read
  incrementally).

## [0.5.0] - 2026-12-06

### Added
- `purevision-io`: video files. `Y4mReader` / `Y4mWriter` (YUV4MPEG2, 4:2:0 and mono, lossless for
  grayscale) and, behind the `mjpeg` feature (on by default in `purevision`), `MjpegAviReader` /
  `MjpegAviWriter` (Motion-JPEG in AVI 1.0 with `idx1` index, pure-Rust JPEG). Both interoperate with
  `ffmpeg` and OpenCV `VideoCapture` / `VideoWriter` (`MJPG`), verified in both directions.
- `FrameSink::finish` (default no-op) to finalize containers.
- `purevision-imgproc`: `frame_to_nv12` (BT.601 limited range, any supported frame format).
- `video_io` example: generate or transcode `.y4m` / `.avi`, optionally writing Canny edges.

### Changed
- `purevision-io` now depends on `purevision-imgproc`; the `camera` feature implies `mjpeg`.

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
