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
├── purevision-imgproc/    # Color conversion, Gaussian/box blur, threshold/Otsu, Sobel, Canny, pyramids, contours
├── purevision-features/   # FAST, Shi-Tomasi corners, BRIEF descriptors & Hamming matching
├── purevision-video/      # Pyramidal Lucas-Kanade optical flow, FPS telemetry
├── purevision-io/         # FrameSource trait, LatestFrameCapture, SyntheticSource, optional CameraSource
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
