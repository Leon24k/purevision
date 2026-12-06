# purevision

> Pure-Rust, zero-OpenCV-FFI computer vision library built for real-time pipelines (`capture → process → track → output`).

[![CI](https://img.shields.io/badge/targets-linux%20%7C%20macos%20%7C%20windows-blue)]()
[![Rust](https://img.shields.io/badge/rust-1.88%2B-orange)]()

## Why `purevision`?

- **100% Pure Rust** — `cargo add purevision` with no C++ toolchain, CMake, `libopencv`, or GStreamer required.
- **Real-Time First** — stride-aware zero-copy `ImageView`s, reusable `BufferPool`, latest-frame capture buffering, and zero-allocation `*_into` operators.
- **Portable SIMD + Parallel** — runtime CPU dispatch (AVX-512 / AVX2 / SSE / NEON) via `pulp` on stable Rust, plus `rayon` row-level parallelism.
- **Ecosystem Friendly** — built-in interoperability with the `image` crate (`DynamicImage`, `ImageBuffer`).

## Workspace Structure

```text
crates/
├── purevision-core/       # Image<P>, ImageView, Frame, PixelFormat, BufferPool, `image` interop
├── purevision-imgproc/    # Color (incl. YUYV/NV12 -> RGB), blur, Sobel, Canny, threshold/Otsu, morphology, resize, warp, pyramids, contours
├── purevision-features/   # FAST-9, Shi-Tomasi, multi-scale ORB, Hamming / cross-check matching, RANSAC homography
├── purevision-video/      # Pyramidal Lucas-Kanade (pyramid reuse, forward-backward check), FPS telemetry
├── purevision-io/         # FrameSource, LatestFrameCapture, SyntheticSource, optional CameraSource (native YUYV/NV12, pure-Rust MJPEG)
└── purevision/            # Umbrella crate + prelude + examples + benchmarks
```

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

## Performance (640x480, 12 threads, `cargo bench -p purevision`)

| Operator | Time |
|---|---|
| RGB -> gray | 0.22 ms |
| YUYV -> RGB | 0.54 ms |
| Gaussian blur (sigma 1.4) | 1.2 ms |
| Canny | 2.4 ms |
| Morphology open (5x5) | 0.38 ms |
| Bilinear resize to 320x240 | 0.44 ms |
| FAST-9 + NMS | 0.95 ms |
| ORB, 500 features, 8 levels | 6.5 ms |
| LK, 40 points, reused pyramid + FB check | 1.3 ms |
| Background subtraction | 0.20 ms |
| SORT update, 30 objects | 0.016 ms |

## Running Tests, Examples & Benchmarks

```bash
# Run full workspace test suite
cargo test --workspace

# Run the real-time synthetic capture -> process -> Lucas-Kanade track -> FPS example
cargo run --release -p purevision --example realtime_pipeline

# Run Criterion benchmarks
cargo bench -p purevision
```

## License

Dual-licensed under MIT or Apache-2.0.
