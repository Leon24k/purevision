<p align="center">
  <img src="assets/logo.svg" alt="purevision" width="380">
</p>

<p align="center">
  <b>Real-time computer vision in pure Rust.</b><br>
  No OpenCV, no C++ toolchain, no <code>unsafe</code>: <code>capture → process → track → output</code>.
</p>

<p align="center">
  <a href="https://crates.io/crates/purevision"><img src="https://img.shields.io/crates/v/purevision.svg" alt="crates.io"></a>
  <a href="https://docs.rs/purevision"><img src="https://img.shields.io/docsrs/purevision" alt="docs.rs"></a>
  <a href="https://github.com/Leon24k/purevision/actions/workflows/ci.yml"><img src="https://github.com/Leon24k/purevision/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B-orange" alt="MSRV 1.88">
  <img src="https://img.shields.io/badge/unsafe-forbidden-success" alt="unsafe forbidden">
  <img src="https://img.shields.io/crates/l/purevision.svg" alt="MIT OR Apache-2.0">
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#whats-inside">What's inside</a> ·
  <a href="https://docs.rs/purevision/latest/purevision/guide/">Guide</a> ·
  <a href="#performance-vs-opencv">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="purevision demo: input, Canny edges, Lucas-Kanade trails, tracked objects" width="640">
</p>

<p align="center"><sub>
  One synthetic scene through four pipelines. Top: input, Canny edges.
  Bottom: Lucas-Kanade point trails, background subtraction + SORT tracks (one color per ID).<br>
  Rendered by the library itself: <code>cargo run --release -p purevision --example demo_reel -- demo.avi</code>
</sub></p>

## Why `purevision`?

- **100% Pure Rust** — `cargo add purevision` with no C++ toolchain, CMake, `libopencv`, or GStreamer required.
- **Real-Time First** — stride-aware zero-copy `ImageView`s, reusable `BufferPool`, latest-frame capture buffering, and zero-allocation `*_into` operators.
- **Fast without `unsafe`** — on par with OpenCV on most operators ([benchmarks](#performance-vs-opencv)): fixed-point, branch-free inner loops that the compiler vectorizes, AVX2 / AVX-512 picked at run time (no `RUSTFLAGS` needed), and `rayon` row-band parallelism.
- **Ecosystem Friendly** — built-in interoperability with the `image` crate (`DynamicImage`, `ImageBuffer`).

## What's inside

| Area | Operators |
|---|---|
| **Images** | `Image<P>`, zero-copy `ImageView` / ROI, `Frame`, `BufferPool`, `image` crate interop |
| **Color** | RGB/BGR/RGBA/BGRA → gray, YUYV / NV12 → RGB or gray |
| **Filtering** | Gaussian blur, Sobel, Canny, threshold / Otsu, CLAHE, morphology, pyramids |
| **Geometry** | Resize, perspective & affine warp, Brown-Conrady lens undistortion & precomputed Q11 `RemapTable`, contours, Hough lines |
| **Drawing** | Lines, rectangles, circles, markers, built-in bitmap text (all clipped) |
| **Features** | FAST-9, Shi-Tomasi, min-eigenvalue corner map, multi-scale ORB, Dalal-Triggs HOG, Hamming matching, RANSAC + Levenberg-Marquardt homography |
| **ML Bridge** | Aspect-preserving `letterbox` + coordinate unmapping, LUT-accelerated `CHW`/`HWC` `f32` tensor normalization (`ZERO_ONE`, `IMAGENET`, `CLIP`), `nms` / `class_aware_nms` / `soft_nms`, `BBox::giou` |
| **Motion** | Pyramidal Lucas-Kanade, background subtraction, SORT & two-stage **ByteTrack** multi-object trackers |
| **I/O** | Y4M and Motion-JPEG AVI files, webcams (`camera` feature), latest-frame capture thread |

Every operator has an allocating form (`canny`) and a zero-allocation form (`canny_into`) for real-time loops.

## Workspace Structure

```text
crates/
├── purevision-core/       # Image<P>, ImageView, Frame, PixelFormat, BufferPool, `image` interop
├── purevision-imgproc/    # Color (incl. YUYV/NV12 -> RGB), blur, Sobel, Canny, threshold/Otsu, morphology, resize, warp, pyramids, contours
├── purevision-features/   # FAST-9, Shi-Tomasi, multi-scale ORB, Hamming / cross-check matching, RANSAC homography
├── purevision-video/      # Lucas-Kanade (pyramid reuse, forward-backward check), background subtraction, SORT tracker, FPS
├── purevision-io/         # FrameSource/FrameSink, LatestFrameCapture, Y4M + MJPEG-AVI files, optional CameraSource
└── purevision/            # Umbrella crate + prelude + examples + benchmarks
```

## Install

```toml
[dependencies]
purevision = "1"                                          # imgproc, features, tracking, video files
# purevision = { version = "1", features = ["camera"] }  # + native webcam capture
```

| Feature | Default | What it adds |
|---|---|---|
| `parallel` | yes | Rayon row-band parallelism |
| `simd` | yes | Run-time AVX2 / AVX-512 dispatch on x86-64 (via `pulp`) |
| `image-interop` | yes | Conversions to/from the `image` crate |
| `mjpeg` | yes | Motion-JPEG AVI reader/writer |
| `camera` | no | Webcams via `nokhwa` (Media Foundation, AVFoundation, V4L2); Linux needs `libclang-dev` |

The **[user guide](https://docs.rs/purevision/latest/purevision/guide/)** walks through every
part of the library with tested examples.

## Quickstart

```rust
use purevision::prelude::*;

fn main() -> Result<()> {
    let mut source = SyntheticSource::new(640, 480, 30.0)?;
    let mut gray = Image::<Gray8>::new(640, 480)?;
    let mut blurred = Image::<Gray8>::new(640, 480)?;
    let mut edges = Image::<Gray8>::new(640, 480)?;

    if let Some(frame) = source.next_frame()? {
        frame_to_gray_into(&frame, &mut gray)?;
        gaussian_blur_into(gray.as_view(), &mut blurred, 1.4)?;
        canny_into(blurred.as_view(), &mut edges, 40.0, 100.0)?;
        let contours = find_contours(edges.as_view())?;
        println!("Detected {} contours", contours.len());
    }
    Ok(())
}
```

## Feature Matching & Homography

```bash
cargo run --release -p purevision --example orb_homography                  # synthetic, prints error vs truth
cargo run --release -p purevision --example orb_homography -- a.png b.png   # align your own images
```

## Multi-Object Tracking & ML Pipeline Glue

```bash
cargo run --release -p purevision --example track_objects [-- tracks.avi]
cargo run --release -p purevision --example ml_pipeline
```

- **Static-camera tracking:** `BackgroundSubtractor` -> `morphology_into(Open)` -> `find_contours` -> `MultiObjectTracker` (SORT).
- **ML detector glue (`ort` / `burn` / `candle` / `tract`):** `prepare_rgb_tensor_into` (letterbox + CHW/HWC `f32` normalization) -> model inference -> `LetterboxInfo::unmap_xywh` -> `class_aware_nms` / `soft_nms` -> `ByteTracker` (two-stage high/low-confidence tracking that preserves IDs through occlusions).

## Video Files

```bash
cargo run --release -p purevision --example video_io -- out.avi                  # synthetic -> MJPEG AVI
cargo run --release -p purevision --example video_io -- in.avi out.y4m edges     # Canny edges, lossless Y4M
```

`Y4mReader`/`Y4mWriter` (raw YUV 4:2:0 or mono) and `MjpegAviReader`/`MjpegAviWriter` (`mjpeg` feature) are plain
`FrameSource`/`FrameSink`s, so they plug into the same loop as cameras. Files open in `ffmpeg`, VLC and OpenCV;
`.avi` files written by OpenCV's `VideoWriter` with fourcc `MJPG` read back. Other codecs (H.264, VP9) are out of
scope: transcode with `ffmpeg -i in.mp4 -c:v mjpeg -q:v 3 out.avi` or `-pix_fmt yuv420p out.y4m`.

## Live Webcam

```bash
cargo run --release -p purevision --example live_webcam --features camera [-- <device_index> [max_frames]]
```

Available cameras are listed at startup (`list_cameras()`); virtual cameras (OBS, screen-share tools) show
up too, so pick the device index explicitly. `CameraSource::open` falls back to the next-best mode when a
camera advertises a mode it cannot actually stream.

Opens the camera on a background thread (`LatestFrameCapture::spawn_with`, camera handles are not `Send`),
tracks Shi-Tomasi corners with forward-backward-checked Lucas-Kanade, and shows them in a window (`minifb`,
dev-dependency only, the library stays headless). Frames arrive in the camera's native format: YUYV/NV12 are
used without conversion, MJPEG is decoded by the pure-Rust `zune-jpeg`.

Hardware smoke test: `cargo test -p purevision-io --features camera -- --ignored --nocapture`.
Headless check of every pipeline on live frames: `cargo run --release -p purevision --example camera_check --features camera`.

## Performance vs OpenCV

Identical 640x480 input, AMD Ryzen 5 6600H (6C/12T), Windows 11, Rust 1.100 `--release` (default features)
vs OpenCV 5.0.0 (`opencv-python`, 12 threads). Each number is the median of 60 calls, best of 7 runs for
both libraries, in milliseconds. Ratio = purevision / OpenCV (below 1.0 means purevision is faster).

| Operator (640x480) | purevision | OpenCV | ratio |
|---|---:|---:|---:|
| rgb_to_gray | 0.024 | 0.034 | 0.7x |
| gaussian_blur_s1.4 | 0.086 | 0.063 | 1.4x |
| sobel_xy_f32 | 0.489 | 0.521 | 0.9x |
| canny_50_150 | 0.636 | 0.621 | 1.0x |
| otsu_threshold | 0.228 | 0.194 | 1.2x |
| morph_open_5x5 | 0.079 | 0.077 | 1.0x |
| resize_bilinear_320x240 | 0.008 | 0.013 | 0.6x |
| pyr_down | 0.018 | 0.020 | 0.9x |
| warp_perspective_bilinear | 0.196 | 0.117 | 1.7x |
| hough_lines_t80 | 2.190 | 2.331 | 0.9x |
| find_contours_external | 0.247 | 0.214 | 1.2x |
| fast9_t20_nms | 0.164 | 0.179 | 0.9x |
| good_features_40 | 1.200 | 3.140 | 0.4x |
| orb_500 | 2.478 | 3.306 | 0.7x |
| match_hamming_crosscheck | 0.805 | 1.223 | 0.7x |
| find_homography_ransac_200 | 0.041 | 0.470 | 0.1x |
| lk_40pts_3levels | 0.286 | 0.588 | 0.5x |
| background_subtraction | 0.166 | 1.380 | 0.1x |

Accuracy on identical input: Canny edges agree with OpenCV (`L2gradient=True`) on 99.99% of pixels; the
Gaussian blur differs from OpenCV's 11x11 kernel by 0.15 gray levels on average (max 2).
Two rows are not like-for-like: `background_subtraction` compares our single-Gaussian model with OpenCV's
MOG2 (a heavier mixture model), and OpenCV's `findHomography` adds Levenberg-Marquardt refinement.
The resize row is an exact 2x downscale, which both libraries special-case.

Checked against OpenCV on real photographs too (three 427x640 to 640x427 photos): `pyr_down` and
morphological opening are bit-identical, Canny agrees on 99.98% of pixels or more, `hough_lines` returns
the same lines in the same order, Shi-Tomasi picks the same 100 corners within 2 px, and ORB + RANSAC
recovers a known perspective warp to about 1 px. FAST finds a similar number of corners but only about
three quarters coincide, because the non-maximum suppression score is defined differently.

Reproduce:

```bash
cargo run --release -p purevision --example bench_compare -- <dir>
python benches/opencv_compare.py <dir>    # needs opencv-python + numpy
```

Criterion micro-benchmarks: `cargo bench -p purevision`.

## Running Tests, Examples & Benchmarks

```bash
# Run full workspace test suite
cargo test --workspace

# Run the real-time synthetic capture -> process -> Lucas-Kanade track -> FPS example
cargo run --release -p purevision --example realtime_pipeline

# Run Criterion benchmarks
cargo bench -p purevision
```

## Stability

From 1.0, `purevision` follows [Semantic Versioning](https://semver.org/): no breaking API changes before
2.0. Public enums are `#[non_exhaustive]`, so new pixel formats, errors or modes are not breaking. The
minimum supported Rust version (currently 1.88, checked in CI) may rise only in minor releases.
Tested on Linux, macOS and Windows in CI; the crate forbids `unsafe` code.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
