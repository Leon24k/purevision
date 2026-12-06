# purevision

> Pure-Rust, zero-OpenCV-FFI computer vision library built for real-time pipelines (`capture → process → track → output`).

[![CI](https://img.shields.io/badge/targets-linux%20%7C%20macos%20%7C%20windows-blue)]()
[![Rust](https://img.shields.io/badge/rust-1.88%2B-orange)]()

## Why `purevision`?

- **100% Pure Rust** — `cargo add purevision` with no C++ toolchain, CMake, `libopencv`, or GStreamer required.
- **Real-Time First** — stride-aware zero-copy `ImageView`s, reusable `BufferPool`, latest-frame capture buffering, and zero-allocation `*_into` operators.
- **Fast without `unsafe`** — fixed-point, branch-free inner loops that the compiler auto-vectorizes, plus `rayon` row-band parallelism. Build with `RUSTFLAGS="-C target-cpu=native"` to let it use AVX2/AVX-512.
- **Ecosystem Friendly** — built-in interoperability with the `image` crate (`DynamicImage`, `ImageBuffer`).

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
| `image-interop` | yes | Conversions to/from the `image` crate |
| `mjpeg` | yes | Motion-JPEG AVI reader/writer |
| `camera` | no | Webcams via `nokhwa` (Media Foundation, AVFoundation, V4L2); Linux needs `libclang-dev` |

The **[user guide](crates/purevision/src/guide.rs)** (`purevision::guide` on docs.rs) walks through every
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

## Multi-Object Tracking

```bash
cargo run --release -p purevision --example track_objects [-- tracks.avi]
```

Static-camera pipeline: `BackgroundSubtractor` -> `morphology_into(Open)` -> `find_contours` -> `MultiObjectTracker`
(SORT). Any detector that yields boxes can feed the tracker; IDs persist through short occlusions (`max_age`).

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

## Performance vs OpenCV

Median of 60 runs on identical 640x480 input, AMD Ryzen 5 6600H (6C/12T), Windows 11, Rust 1.100 `--release`
vs OpenCV 5.0.0 (`opencv-python`, 12 threads). Ratio = purevision / OpenCV (lower is better for purevision).

| Operator (640x480) | purevision | OpenCV | ratio |
|---|---:|---:|---:|
| rgb_to_gray | 0.059 | 0.039 | 1.5x |
| gaussian_blur_s1.4 | 0.283 | 0.107 | 2.6x |
| sobel_xy_f32 | 0.681 | 0.568 | 1.2x |
| canny_50_150 | 0.756 | 0.750 | 1.0x |
| otsu_threshold | 0.247 | 0.219 | 1.1x |
| morph_open_5x5 | 0.306 | 0.083 | 3.7x |
| resize_bilinear_320x240 | 0.101 | 0.014 | 7.4x |
| pyr_down | 0.050 | 0.021 | 2.4x |
| warp_perspective_bilinear | 0.731 | 0.144 | 5.1x |
| find_contours_external | 0.245 | 0.242 | 1.0x |
| fast9_t20_nms | 0.476 | 0.187 | 2.5x |
| good_features_40 | 5.156 | 3.304 | 1.6x |
| orb_500 | 5.133 | 3.435 | 1.5x |
| match_hamming_crosscheck | 1.195 | 1.400 | 0.9x |
| find_homography_ransac_200 | 0.043 | 0.505 | 0.1x |
| lk_40pts_3levels | 0.568 | 0.691 | 0.8x |
| background_subtraction | 0.195 | 1.460 | 0.1x |

Accuracy on identical input: Canny edges agree with OpenCV (`L2gradient=True`) on 99.99% of pixels; the
Gaussian blur differs from OpenCV's 11x11 kernel by 0.15 gray levels on average (max 2).
`background_subtraction` compares our single-Gaussian model with OpenCV's MOG2 (a heavier mixture model), and
OpenCV's `findHomography` adds Levenberg-Marquardt refinement, so those two rows are not like-for-like.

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
