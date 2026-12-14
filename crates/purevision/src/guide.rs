//! # User guide
//!
//! A tour of `purevision` from first image to a tracked video. Every snippet here is compiled and
//! run by `cargo test`, so it stays correct as the library evolves.
//!
//! 1. [Images, views and frames](#1-images-views-and-frames)
//! 2. [A zero-allocation processing loop](#2-a-zero-allocation-processing-loop)
//! 3. [Features, matching and homographies](#3-features-matching-and-homographies)
//! 4. [Sparse optical flow](#4-sparse-optical-flow)
//! 5. [Detecting and tracking moving objects](#5-detecting-and-tracking-moving-objects)
//! 6. [Video files](#6-video-files)
//! 7. [Cameras](#7-cameras)
//! 8. [Lines and overlays](#8-lines-and-overlays)
//! 9. [ML preprocessing, NMS and `ByteTrack`](#9-ml-preprocessing-nms-and-bytetrack)
//! 10. [Lens undistortion and CLAHE](#10-lens-undistortion-and-clahe)
//! 11. [Performance checklist](#11-performance-checklist)
//!
//! ## 1. Images, views and frames
//!
//! [`Image<P>`](crate::core::Image) owns typed pixels (`Gray8`, `Rgb8`, `GrayF32`, ...) with a row
//! stride. [`ImageView`](crate::core::ImageView) borrows one, possibly as a region of interest,
//! without copying. Every operator takes views, so ROIs work everywhere.
//!
//! ```
//! use purevision::prelude::*;
//!
//! let mut img = Image::<Gray8>::new(64, 48)?;
//! img.fill(&[30]);
//! for y in 10..20 {
//!     img.row_mut(y)[20..40].fill(220); // a bright bar
//! }
//!
//! // A view of just the bar's neighbourhood: no copy, stride is preserved.
//! let roi = img.as_view().subview(Rect::new(16, 6, 28, 18))?;
//! let (mask, t) = otsu_threshold(roi)?;
//! assert!((30..220).contains(&t)); // pixels above `t` become 255
//! assert_eq!(mask.row(8)[10], 255);
//! # Ok::<(), VisionError>(())
//! ```
//!
//! Cameras and video files produce a [`Frame`](crate::core::Frame): raw bytes in a runtime
//! [`PixelFormat`](crate::core::PixelFormat) (`Rgb8`, `Yuyv`, `Nv12`, ...) plus a timestamp and a
//! sequence number. Convert once at the start of the pipeline:
//!
//! ```
//! use purevision::prelude::*;
//!
//! let mut source = SyntheticSource::new(320, 240, 30.0)?;
//! let frame = source.next_frame()?.expect("synthetic sources are endless by default");
//! let gray = frame_to_gray(&frame)?; // YUYV/NV12 take the luma plane directly, no conversion
//! let rgb = frame_to_rgb(&frame)?;
//! assert_eq!((gray.width(), rgb.height()), (320, 240));
//! # Ok::<(), VisionError>(())
//! ```
//!
//! With the default `image-interop` feature, `Image` converts to and from the `image` crate's
//! buffers (`GrayImage::try_from(img)`, `Frame::try_from(dynamic_image)`).
//!
//! ## 2. A zero-allocation processing loop
//!
//! Each operator comes in two forms: `gaussian_blur(src, ..) -> Image` allocates, while
//! `gaussian_blur_into(src, &mut dst, ..)` reuses `dst` (resizing it if needed). Allocate buffers
//! once before the loop and the steady state allocates (almost) nothing:
//!
//! ```
//! use purevision::prelude::*;
//!
//! let (w, h) = (320, 240);
//! let mut source = SyntheticSource::new(w, h, 60.0)?.with_max_frames(10);
//! let mut gray = Image::<Gray8>::new(w, h)?;
//! let mut blurred = Image::<Gray8>::new(w, h)?;
//! let mut edges = Image::<Gray8>::new(w, h)?;
//! let mut mask = Image::<Gray8>::new(w, h)?;
//! let mut clean = Image::<Gray8>::new(w, h)?;
//!
//! while let Some(frame) = source.next_frame()? {
//!     frame_to_gray_into(&frame, &mut gray)?;
//!     gaussian_blur_into(gray.as_view(), &mut blurred, 1.4)?;
//!     canny_into(blurred.as_view(), &mut edges, 50.0, 150.0)?;
//!
//!     otsu_threshold_into(blurred.as_view(), &mut mask)?;
//!     morphology_into(mask.as_view(), &mut clean, MorphOp::Open, 2)?; // drop specks
//!     for blob in find_contours(clean.as_view())?.iter().filter(|c| c.area > 100.0) {
//!         let bb = blob.bounding_box;
//!         assert!(bb.right() <= w && bb.bottom() <= h);
//!     }
//! }
//! # Ok::<(), VisionError>(())
//! ```
//!
//! Other building blocks: `threshold`, `box_blur`, `sobel_gradients`, `erode`/`dilate`,
//! `resize` (nearest/bilinear, any 8-bit pixel type), `pyr_down` / `build_gaussian_pyramid`,
//! `warp_perspective`.
//!
//! ## 3. Features, matching and homographies
//!
//! Multi-scale ORB gives rotation-aware binary descriptors; cross-checked Hamming matching plus
//! RANSAC recovers the geometric relation between two views:
//!
//! ```
//! use purevision::prelude::*;
//!
//! // A scene of random rectangles (asymmetric, unlike a checkerboard, whose corners look the
//! // same after a half turn) and the same scene seen through a known perspective transform.
//! let mut scene = Image::<Gray8>::new(320, 240)?;
//! scene.fill(&[128]);
//! let mut state = 7_u32;
//! let mut rand = |m: usize| {
//!     state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
//!     (state >> 8) as usize % m
//! };
//! for _ in 0..70 {
//!     let (x, y, w, h, v) = (rand(320), rand(240), 6 + rand(40), 6 + rand(40), rand(256));
//!     for yy in y..(y + h).min(240) {
//!         scene.row_mut(yy)[x..(x + w).min(320)].fill(v as u8);
//!     }
//! }
//! let scene = gaussian_blur(scene.as_view(), 0.8)?;
//! let truth = Homography::from_rows([[0.98, -0.12, 14.0], [0.10, 0.97, -6.0], [0.0, 0.0, 1.0]]);
//! let view = warp_perspective(scene.as_view(), 320, 240, &truth, Interpolation::Bilinear)?;
//!
//! let orb = OrbParams { max_features: 400, ..OrbParams::default() };
//! let (kp1, d1) = detect_and_compute_orb(scene.as_view(), orb)?;
//! let (kp2, d2) = detect_and_compute_orb(view.as_view(), orb)?;
//! let matches = match_hamming_cross_check(&d1, &d2, 64);
//!
//! let src: Vec<Point2f> = matches.iter().map(|m| kp1[m.query_idx].pt).collect();
//! let dst: Vec<Point2f> = matches.iter().map(|m| kp2[m.train_idx].pt).collect();
//! let estimate = find_homography(&src, &dst, RansacParams::default())?.expect("enough matches");
//!
//! // The recovered transform maps the image center where the true one does.
//! let c = Point2f::new(160.0, 120.0);
//! let (a, b) = (estimate.homography.apply(c).unwrap(), truth.apply(c).unwrap());
//! assert!(a.distance(b) < 2.0, "{a:?} vs {b:?}");
//! # Ok::<(), VisionError>(())
//! ```
//!
//! `detect_fast` and `good_features_to_track` (Shi-Tomasi) are the cheaper detectors when
//! descriptors are not needed.
//!
//! ## 4. Sparse optical flow
//!
//! Pyramidal Lucas-Kanade follows points between consecutive frames. In a video loop keep the
//! previous frame's pyramid and only build the new one; the forward-backward check rejects
//! unreliable tracks:
//!
//! ```
//! use purevision::prelude::*;
//!
//! let mut source = SyntheticSource::new(320, 240, 60.0)?.with_max_frames(5);
//! let params = LkParams { fb_max_error: Some(1.0), ..LkParams::default() };
//! let (mut prev_pyr, mut next_pyr) = (Vec::new(), Vec::new());
//! let mut points: Vec<Point2f> = Vec::new();
//!
//! while let Some(frame) = source.next_frame()? {
//!     let gray = frame_to_gray(&frame)?;
//!     build_gaussian_pyramid_into(gray.as_view(), params.pyramid_levels, &mut next_pyr)?;
//!     if points.is_empty() {
//!         let corners = good_features_to_track(gray.as_view(), ShiTomasiParams::default())?;
//!         points = corners.into_iter().map(|k| k.pt).collect();
//!     } else {
//!         let flow = calc_optical_flow_pyr_lk_from_pyramids(&prev_pyr, &next_pyr, &points, params)?;
//!         points = flow.into_iter().filter(|f| f.status).map(|f| f.next).collect();
//!     }
//!     std::mem::swap(&mut prev_pyr, &mut next_pyr);
//! }
//! assert!(!points.is_empty());
//! # Ok::<(), VisionError>(())
//! ```
//!
//! ## 5. Detecting and tracking moving objects
//!
//! For a static camera, [`BackgroundSubtractor`](crate::video::BackgroundSubtractor) yields a
//! foreground mask; blobs become boxes and
//! [`MultiObjectTracker`](crate::video::MultiObjectTracker) (SORT) gives them persistent IDs. Any
//! detector that outputs boxes can feed the tracker.
//!
//! ```
//! use purevision::prelude::*;
//!
//! let (w, h) = (160, 120);
//! let mut bg = BackgroundSubtractor::new(BackgroundParams::default())?;
//! let mut tracker = MultiObjectTracker::new(SortParams::default())?;
//! let (mut mask, mut clean) = (Image::<Gray8>::new(w, h)?, Image::<Gray8>::new(w, h)?);
//! let mut ids = std::collections::BTreeSet::new();
//!
//! for t in 0..30 {
//!     // Static background; from frame 5 a 12x12 square moves right by 2 px per frame.
//!     let mut img = Image::<Gray8>::new(w, h)?;
//!     img.fill(&[60]);
//!     if t >= 5 {
//!         for y in 50..62 {
//!             img.row_mut(y)[2 * t..2 * t + 12].fill(200);
//!         }
//!     }
//!     bg.apply(img.as_view(), &mut mask)?;
//!     morphology_into(mask.as_view(), &mut clean, MorphOp::Open, 1)?;
//!     let boxes: Vec<BBox> = find_contours(clean.as_view())?
//!         .into_iter()
//!         .map(|c| BBox::from(c.bounding_box))
//!         .collect();
//!     for track in tracker.update(&boxes) {
//!         ids.insert(track.id);
//!     }
//! }
//! assert_eq!(ids.len(), 1, "one object, one identity");
//! # Ok::<(), VisionError>(())
//! ```
//!
//! ## 6. Video files
//!
//! [`Y4mReader`](crate::io::Y4mReader) / [`Y4mWriter`](crate::io::Y4mWriter) handle lossless raw
//! YUV, [`MjpegAviReader`](crate::io::MjpegAviReader) /
//! [`MjpegAviWriter`](crate::io::MjpegAviWriter) (`mjpeg` feature, on by default) compressed
//! Motion-JPEG that VLC, `ffmpeg` and `OpenCV` play. They are ordinary
//! [`FrameSource`](crate::io::FrameSource)s and [`FrameSink`](crate::io::FrameSink)s:
//!
//! ```
//! use std::io::Cursor;
//! use purevision::prelude::*;
//! # #[cfg(feature = "mjpeg")] {
//!
//! let mut avi = Vec::new();
//! {
//!     let mut writer = MjpegAviWriter::new(Cursor::new(&mut avi), 30.0, 90)?;
//!     let mut source = SyntheticSource::new(160, 120, 30.0)?.with_max_frames(3);
//!     while let Some(frame) = source.next_frame()? {
//!         writer.write_frame(&frame)?;
//!     }
//!     writer.finish()?; // writes the index; also done (ignoring errors) on drop
//! }
//! let mut reader = MjpegAviReader::new(Cursor::new(&avi))?;
//! assert_eq!(reader.frame_rate(), 30.0);
//! let mut n = 0;
//! while reader.next_frame()?.is_some() {
//!     n += 1;
//! }
//! assert_eq!(n, 3);
//! # }
//! # Ok::<(), VisionError>(())
//! ```
//!
//! Files: `Y4mReader::open(path)`, `MjpegAviWriter::create(path, fps, quality)`. Other codecs
//! are out of scope; convert with `ffmpeg -i in.mp4 -c:v mjpeg -q:v 3 out.avi`.
//!
//! ## 7. Cameras
//!
//! Enable the `camera` feature. Camera handles are not `Send`, so open them *on* the capture
//! thread with [`LatestFrameCapture::spawn_with`](crate::io::LatestFrameCapture::spawn_with);
//! the processing loop then always gets the newest frame and slow processing drops stale frames
//! instead of building latency.
//!
//! ```ignore
//! use std::time::Duration;
//! use purevision::prelude::*;
//!
//! for cam in list_cameras()? {
//!     println!("{}: {}", cam.index, cam.name);
//! }
//! let capture = LatestFrameCapture::spawn_with(|| {
//!     CameraSource::open(CameraConfig { device_index: 0, resolution: Some(Size::new(640, 480)) })
//! })?;
//! while let Some(frame) = capture.recv_timeout(Duration::from_secs(2))? {
//!     let gray = frame_to_gray(&frame)?;
//!     // ... process ...
//! }
//! # Ok::<(), VisionError>(())
//! ```
//!
//! On macOS the first `open` triggers the system permission prompt
//! ([`ensure_permission`](crate::io) is called for you). See the `live_webcam` example.
//!
//! ## 8. Lines and overlays
//!
//! `hough_lines` finds straight lines in an edge map, and the `draw_*` functions annotate any
//! 8-bit image (they clip, so coordinates may fall outside it):
//!
//! ```
//! use purevision::prelude::*;
//!
//! let mut gray = Image::<Gray8>::new(160, 120)?;
//! for y in 60..120 {
//!     gray.row_mut(y).fill(200); // a horizontal step edge at y = 60
//! }
//! let edges = canny(gray.as_view(), 50.0, 150.0)?;
//! let lines = hough_lines(edges.as_view(), 1.0, std::f32::consts::PI / 180.0, 100)?;
//! let line = lines[0]; // strongest first: x * cos(theta) + y * sin(theta) = rho
//! assert!((line.theta - std::f32::consts::FRAC_PI_2).abs() < 0.02);
//!
//! // Annotate a color copy.
//! let rgb: Vec<u8> = gray.as_raw_slice().iter().flat_map(|&g| [g; 3]).collect();
//! let mut out = Image::<Rgb8>::from_vec(160, 120, rgb)?;
//! let y = line.rho; // for a horizontal line, rho is its y
//! draw_line(&mut out, Point2f::new(0.0, y), Point2f::new(159.0, y), &[255, 0, 0], 2);
//! draw_rect(&mut out, Point2f::new(10.0, 10.0), Point2f::new(60.0, 40.0), &[0, 255, 0], 1);
//! draw_text(&mut out, 12, 44, "ROI 1", &[0, 255, 0], 1);
//! # Ok::<(), VisionError>(())
//! ```
//!
//! `warp_affine` with `Homography::rotation` rotates and scales about a point; `draw_circle` and
//! `draw_marker` cover keypoints.
//!
//! ## 9. ML preprocessing, NMS and `ByteTrack`
//!
//! `purevision` pairs directly with Rust inference engines (`ort`, `burn`, `candle`, `tract`):
//! `prepare_rgb_tensor_into` letterboxes a frame and normalizes it to a flat `CHW` or `HWC` `f32`
//! tensor, `LetterboxInfo::unmap_xywh` maps predicted boxes back to source pixels,
//! `class_aware_nms` (or `soft_nms`) filters duplicates, and [`ByteTracker`](crate::video::ByteTracker)
//! keeps IDs alive across low-confidence occlusions:
//!
//! ```
//! use purevision::prelude::*;
//!
//! let mut src = Image::<Rgb8>::new(640, 480)?;
//! src.fill(&[128, 64, 32]);
//! let mut scratch = Image::<Rgb8>::new(640, 640)?;
//! let mut tensor = Vec::new();
//! let lb = prepare_rgb_tensor_into(
//!     src.as_view(),
//!     &mut scratch,
//!     &mut tensor,
//!     640,
//!     640,
//!     [114, 114, 114],
//!     TensorLayout::Chw,
//!     TensorNorm::ZERO_ONE,
//! )?;
//! assert_eq!(tensor.len(), 3 * 640 * 640);
//!
//! // Map model boxes back to 640x480, apply class-aware NMS, then update ByteTracker.
//! let (x, y, w, h) = lb.unmap_xywh(100.0, 180.0, 60.0, 60.0);
//! let dets = [
//!     Detection::new(BBox::new(x, y, w, h), 0.9, 0),
//!     Detection::new(BBox::new(x + 2.0, y + 2.0, w, h), 0.7, 0), // duplicate
//! ];
//! let kept = class_aware_nms(&dets, 0.45, 0.1)?;
//! assert_eq!(kept, vec![0]);
//!
//! let mut tracker = ByteTracker::new(ByteTrackParams::default())?;
//! let active = tracker.update(&[dets[kept[0]]]);
//! assert_eq!(active[0].id, 1);
//! # Ok::<(), VisionError>(())
//! ```
//!
//! See the `ml_pipeline` example (`cargo run --release -p purevision --example ml_pipeline`).
//!
//! ## 10. Lens undistortion and CLAHE
//!
//! Precompute a [`RemapTable::undistort`](crate::imgproc::RemapTable::undistort) once from your
//! camera's Brown-Conrady calibration parameters, then undistort every incoming frame with a fast
//! fixed-point lookup via `remap_into`. For low-light or unevenly lit footage, `clahe_into`
//! boosts local contrast without amplifying flat-region noise:
//!
//! ```
//! use purevision::prelude::*;
//!
//! let k = CameraIntrinsics::new(520.0, 520.0, 160.0, 120.0)?;
//! let d = Distortion::new(-0.2, 0.05, 0.0, 0.0, 0.0);
//! let map = RemapTable::undistort(Size::new(320, 240), k, d, None)?;
//!
//! let mut gray = Image::<Gray8>::new(320, 240)?;
//! gray.fill(&[80]);
//! let mut undist = Image::<Gray8>::new(1, 1)?;
//! let mut eq = Image::<Gray8>::new(1, 1)?;
//! remap_into(gray.as_view(), &mut undist, &map, Interpolation::Bilinear)?;
//! clahe_into(undist.as_view(), &mut eq, ClaheParams::default())?;
//! assert_eq!(eq.size(), Size::new(320, 240));
//! # Ok::<(), VisionError>(())
//! ```
//!
//! ## 11. Performance checklist
//!
//! - Build with `--release`. AVX2 / AVX-512 code paths are chosen at run time (`simd` feature, on by
//!   default), so no `RUSTFLAGS` are needed.
//! - Reuse buffers with the `*_into` operators and keep pyramids across frames.
//! - Work on grayscale as early as possible; YUYV/NV12 camera frames give luma for free.
//! - Downscale (`pyr_down`, `resize`) before expensive detectors like ORB.
//! - The `parallel` feature (default) splits rows across a Rayon pool; set `RAYON_NUM_THREADS`
//!   to leave cores for other work, or disable the feature for single-threaded builds.
//! - Measure: `cargo run --release --example bench_compare` prints per-operator timings, and
//!   `FpsMeter` tracks loop throughput.
