//! ML vision preprocessing: aspect-preserving letterboxing with coordinate unmapping and
//! fast LUT-accelerated `u8` -> `f32` tensor conversion (`CHW` / `HWC`) for ONNX (`ort`),
//! `burn`, `candle`, and `tract`.

use purevision_core::{Gray8, Image, ImageView, Pixel, Point2f, Result, Rgb8, Size, VisionError};

use crate::resize::{Interpolation, resize_into};
use crate::rows::for_each_row;

/// Memory layout of an output `f32` tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TensorLayout {
    /// Channel-first `[C, H, W]` (`PyTorch`, ONNX Runtime, Burn, Candle).
    #[default]
    Chw,
    /// Channel-last `[H, W, C]` (`TensorFlow`, `TFLite`).
    Hwc,
}

/// Per-channel linear normalization parameters: `out[c] = (px[src_c] * scale - mean[c]) / std[c]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorNorm {
    /// Multiplier applied to raw `u8` pixel values before subtracting `mean` (usually `1.0 / 255.0`).
    pub scale: f32,
    /// Per-channel mean subtracted after scaling.
    pub mean: [f32; 3],
    /// Per-channel standard deviation divided after subtracting `mean`.
    pub std: [f32; 3],
    /// When `true`, swaps red and blue channels (outputs BGR order from an RGB image).
    pub swap_rb: bool,
}

impl TensorNorm {
    /// Scales `0..=255` linearly to `0.0..=1.0` (YOLO, RT-DETR, SAM).
    pub const ZERO_ONE: Self = Self {
        scale: 1.0 / 255.0,
        mean: [0.0, 0.0, 0.0],
        std: [1.0, 1.0, 1.0],
        swap_rb: false,
    };

    /// Standard `ImageNet` RGB normalization (`ResNet`, `ViT`, `DINOv2`, `ConvNeXt`).
    pub const IMAGENET: Self = Self {
        scale: 1.0 / 255.0,
        mean: [0.485, 0.456, 0.406],
        std: [0.229, 0.224, 0.225],
        swap_rb: false,
    };

    /// `OpenAI` `CLIP` RGB normalization.
    pub const CLIP: Self = Self {
        scale: 1.0 / 255.0,
        mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
        std: [0.268_629_54, 0.261_302_6, 0.275_777_1],
        swap_rb: false,
    };

    /// Maps `0..=255` linearly to `-1.0..=1.0` (`MobileNet`, `SigLIP`, diffusion models).
    pub const NEG_ONE_TO_ONE: Self = Self {
        scale: 1.0 / 255.0,
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
        swap_rb: false,
    };

    /// Custom normalization over `[0, 1]` pixels with the given `mean` and `std`.
    pub const fn custom(mean: [f32; 3], std: [f32; 3]) -> Self {
        Self {
            scale: 1.0 / 255.0,
            mean,
            std,
            swap_rb: false,
        }
    }

    /// Sets whether red and blue channels are swapped (RGB -> BGR).
    #[must_use]
    pub const fn with_swap_rb(mut self, swap_rb: bool) -> Self {
        self.swap_rb = swap_rb;
        self
    }

    fn build_luts(self) -> Result<[[f32; 256]; 3]> {
        if !self.scale.is_finite()
            || !self.mean.iter().all(|v| v.is_finite())
            || !self.std.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(VisionError::InvalidParameter {
                name: "norm",
                reason: "scale/mean must be finite and std must be finite and > 0",
            });
        }
        let mut luts = [[0.0_f32; 256]; 3];
        for c in 0..3 {
            let inv_std = 1.0 / self.std[c];
            let mean = self.mean[c];
            for (v, slot) in luts[c].iter_mut().enumerate() {
                *slot = (v as f32 * self.scale - mean) * inv_std;
            }
        }
        Ok(luts)
    }
}

impl Default for TensorNorm {
    fn default() -> Self {
        Self::ZERO_ONE
    }
}

/// Geometry of a [`letterbox_into`] operation, used to map model outputs back to source pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    /// Uniform scale factor applied to source dimensions (`dst_resized / src`).
    pub scale: f32,
    /// Horizontal left padding in destination pixels.
    pub pad_x: usize,
    /// Vertical top padding in destination pixels.
    pub pad_y: usize,
    /// Width of the active resized region inside the destination image.
    pub resized_width: usize,
    /// Height of the active resized region inside the destination image.
    pub resized_height: usize,
    /// Original source dimensions.
    pub src_size: Size,
    /// Target letterboxed dimensions.
    pub dst_size: Size,
}

impl LetterboxInfo {
    /// Maps a point in letterboxed model coordinates back to original source image coordinates,
    /// clamped to `[0, src_size]`.
    pub fn unmap_point(&self, pt: Point2f) -> Point2f {
        let inv = if self.scale > 0.0 {
            1.0 / self.scale
        } else {
            0.0
        };
        let x = ((pt.x - self.pad_x as f32) * inv).clamp(0.0, self.src_size.width as f32);
        let y = ((pt.y - self.pad_y as f32) * inv).clamp(0.0, self.src_size.height as f32);
        Point2f::new(x, y)
    }

    /// Maps an `(x, y, width, height)` bounding box in letterboxed coordinates back to original
    /// source image coordinates, clipped to source bounds.
    pub fn unmap_xywh(&self, x: f32, y: f32, width: f32, height: f32) -> (f32, f32, f32, f32) {
        let p0 = self.unmap_point(Point2f::new(x, y));
        let p1 = self.unmap_point(Point2f::new(x + width, y + height));
        (p0.x, p0.y, (p1.x - p0.x).max(0.0), (p1.y - p0.y).max(0.0))
    }
}

/// Resizes `src` to fit inside `width` x `height` while preserving aspect ratio, centering it and
/// filling the unused borders with `pad_value` (length must equal `P::CHANNELS`, e.g. `&[114, 114, 114]`).
///
/// Returns [`LetterboxInfo`] to invert the transform on predicted boxes/keypoints.
///
/// ```
/// use purevision_core::{Image, Point2f, Rgb8};
/// use purevision_imgproc::{Interpolation, letterbox_into};
///
/// let src = Image::<Rgb8>::new(640, 480)?;
/// let mut dst = Image::<Rgb8>::new(1, 1)?;
/// let info = letterbox_into(
///     src.as_view(),
///     &mut dst,
///     640,
///     640,
///     &[114, 114, 114],
///     Interpolation::Bilinear,
/// )?;
/// assert_eq!((info.pad_x, info.pad_y), (0, 80));
/// assert_eq!(info.unmap_point(Point2f::new(320.0, 320.0)), Point2f::new(320.0, 240.0));
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn letterbox_into<P>(
    src: ImageView<'_, P>,
    dst: &mut Image<P>,
    width: usize,
    height: usize,
    pad_value: &[u8],
    interpolation: Interpolation,
) -> Result<LetterboxInfo>
where
    P: Pixel<Subpixel = u8>,
{
    if width == 0 || height == 0 {
        return Err(VisionError::InvalidDimensions { width, height });
    }
    if pad_value.len() != P::CHANNELS {
        return Err(VisionError::InvalidParameter {
            name: "pad_value",
            reason: "length must equal P::CHANNELS",
        });
    }

    let (sw, sh) = (src.width(), src.height());
    let scale = (width as f32 / sw as f32).min(height as f32 / sh as f32);
    let rw = ((sw as f32 * scale).round() as usize).clamp(1, width);
    let rh = ((sh as f32 * scale).round() as usize).clamp(1, height);
    let pad_x = (width - rw) / 2;
    let pad_y = (height - rh) / 2;

    if rw == width && rh == height {
        resize_into(src, dst, width, height, interpolation)?;
    } else {
        dst.resize_or_alloc(width, height)?;
        let ch = P::CHANNELS;
        let fill_span = |slice: &mut [u8]| {
            for px in slice.chunks_exact_mut(ch) {
                px.copy_from_slice(pad_value);
            }
        };
        // Top & bottom padding bands
        for y in 0..pad_y {
            fill_span(dst.row_mut(y));
        }
        for y in (pad_y + rh)..height {
            fill_span(dst.row_mut(y));
        }
        // Resize active interior and blit into centered region
        let mut resized = Image::<P>::new(rw, rh)?;
        resize_into(src, &mut resized, rw, rh, interpolation)?;
        let left_bytes = pad_x * ch;
        let active_bytes = rw * ch;
        for ry in 0..rh {
            let drow = dst.row_mut(pad_y + ry);
            fill_span(&mut drow[..left_bytes]);
            drow[left_bytes..left_bytes + active_bytes].copy_from_slice(resized.row(ry));
            fill_span(&mut drow[left_bytes + active_bytes..]);
        }
    }

    Ok(LetterboxInfo {
        scale,
        pad_x,
        pad_y,
        resized_width: rw,
        resized_height: rh,
        src_size: Size::new(sw, sh),
        dst_size: Size::new(width, height),
    })
}

/// Allocates and letterboxes `src` into a `width` x `height` image. See [`letterbox_into`].
pub fn letterbox<P>(
    src: ImageView<'_, P>,
    width: usize,
    height: usize,
    pad_value: &[u8],
    interpolation: Interpolation,
) -> Result<(Image<P>, LetterboxInfo)>
where
    P: Pixel<Subpixel = u8>,
{
    let mut dst = Image::<P>::new(width, height)?;
    let info = letterbox_into(src, &mut dst, width, height, pad_value, interpolation)?;
    Ok((dst, info))
}

/// Converts an `Rgb8` view into a normalized `f32` tensor in `dst` (reusing capacity).
///
/// Output length is always `3 * src.width() * src.height()`.
///
/// ```
/// use purevision_core::{Image, Rgb8};
/// use purevision_imgproc::{TensorLayout, TensorNorm, rgb_to_tensor_f32_into};
///
/// let mut img = Image::<Rgb8>::new(2, 2)?;
/// img.fill(&[255, 0, 128]);
/// let mut tensor = Vec::new();
/// rgb_to_tensor_f32_into(img.as_view(), &mut tensor, TensorLayout::Chw, TensorNorm::ZERO_ONE)?;
/// assert_eq!(tensor.len(), 12);
/// assert_eq!(&tensor[0..4], &[1.0; 4]);      // R plane
/// assert_eq!(&tensor[4..8], &[0.0; 4]);      // G plane
/// assert!((tensor[8] - 128.0 / 255.0).abs() < 1e-6); // B plane
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn rgb_to_tensor_f32_into(
    src: ImageView<'_, Rgb8>,
    dst: &mut Vec<f32>,
    layout: TensorLayout,
    norm: TensorNorm,
) -> Result<()> {
    let luts = norm.build_luts()?;
    let (w, h) = (src.width(), src.height());
    let plane = w * h;
    let total = plane.checked_mul(3).ok_or(VisionError::InvalidDimensions {
        width: w,
        height: h,
    })?;
    dst.resize(total, 0.0);

    let (c0, c1, c2) = if norm.swap_rb { (2, 1, 0) } else { (0, 1, 2) };
    let (l0, l1, l2) = (&luts[0], &luts[1], &luts[2]);

    match layout {
        TensorLayout::Hwc => {
            let stride = w * 3;
            for_each_row(
                dst.as_mut_slice(),
                stride,
                h,
                || (),
                |(), y, drow| {
                    let srow = src.row(y);
                    for (o, px) in drow[..stride]
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(srow.as_chunks::<3>().0)
                    {
                        o[0] = l0[usize::from(px[c0])];
                        o[1] = l1[usize::from(px[c1])];
                        o[2] = l2[usize::from(px[c2])];
                    }
                },
            );
        }
        TensorLayout::Chw => {
            let (p0, rest) = dst.split_at_mut(plane);
            let (p1, p2) = rest.split_at_mut(plane);
            #[cfg(feature = "parallel")]
            if plane >= 65_536 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                let band = h.div_ceil(rayon::current_num_threads() * 4).max(1);
                let chunk = band * w;
                p0.par_chunks_mut(chunk)
                    .zip(p1.par_chunks_mut(chunk))
                    .zip(p2.par_chunks_mut(chunk))
                    .enumerate()
                    .for_each(|(b, ((r0, r1), r2))| {
                        let y0 = b * band;
                        for (i, ((dr0, dr1), dr2)) in r0
                            .chunks_exact_mut(w)
                            .zip(r1.chunks_exact_mut(w))
                            .zip(r2.chunks_exact_mut(w))
                            .enumerate()
                        {
                            let srow = src.row(y0 + i);
                            for (((o0, o1), o2), px) in dr0
                                .iter_mut()
                                .zip(dr1.iter_mut())
                                .zip(dr2.iter_mut())
                                .zip(srow.as_chunks::<3>().0)
                            {
                                *o0 = l0[usize::from(px[c0])];
                                *o1 = l1[usize::from(px[c1])];
                                *o2 = l2[usize::from(px[c2])];
                            }
                        }
                    });
                return Ok(());
            }

            for y in 0..h {
                let srow = src.row(y);
                let start = y * w;
                let (dr0, dr1, dr2) = (
                    &mut p0[start..start + w],
                    &mut p1[start..start + w],
                    &mut p2[start..start + w],
                );
                for (((o0, o1), o2), px) in dr0
                    .iter_mut()
                    .zip(dr1.iter_mut())
                    .zip(dr2.iter_mut())
                    .zip(srow.as_chunks::<3>().0)
                {
                    *o0 = l0[usize::from(px[c0])];
                    *o1 = l1[usize::from(px[c1])];
                    *o2 = l2[usize::from(px[c2])];
                }
            }
        }
    }

    Ok(())
}

/// Allocates and converts an `Rgb8` view to a normalized `f32` tensor. See [`rgb_to_tensor_f32_into`].
pub fn rgb_to_tensor_f32(
    src: ImageView<'_, Rgb8>,
    layout: TensorLayout,
    norm: TensorNorm,
) -> Result<Vec<f32>> {
    let mut dst = Vec::new();
    rgb_to_tensor_f32_into(src, &mut dst, layout, norm)?;
    Ok(dst)
}

/// Converts a `Gray8` view into a normalized `[1, H, W]` `f32` tensor in `dst`:
/// `out = (px / 255.0 - mean) / std`.
pub fn gray_to_tensor_f32_into(
    src: ImageView<'_, Gray8>,
    dst: &mut Vec<f32>,
    mean: f32,
    std: f32,
) -> Result<()> {
    if !mean.is_finite() || !std.is_finite() || std <= 0.0 {
        return Err(VisionError::InvalidParameter {
            name: "mean/std",
            reason: "mean must be finite and std must be finite and > 0",
        });
    }
    let mut lut = [0.0_f32; 256];
    let inv_std = 1.0 / std;
    for (v, slot) in lut.iter_mut().enumerate() {
        *slot = (v as f32 * (1.0 / 255.0) - mean) * inv_std;
    }

    let (w, h) = (src.width(), src.height());
    dst.resize(w * h, 0.0);
    for_each_row(
        dst.as_mut_slice(),
        w,
        h,
        || (),
        |(), y, drow| {
            for (o, &p) in drow[..w].iter_mut().zip(src.row(y)) {
                *o = lut[usize::from(p)];
            }
        },
    );
    Ok(())
}

/// One-shot ML input preprocessing: letterboxes `src` into `scratch` (`width` x `height`, padded
/// with `pad_color`) and converts it into a normalized `f32` tensor in `dst`.
///
/// Reuses both `scratch` and `dst` across frames so steady-state ML loops perform minimal allocations.
#[allow(clippy::too_many_arguments)]
pub fn prepare_rgb_tensor_into(
    src: ImageView<'_, Rgb8>,
    scratch: &mut Image<Rgb8>,
    dst: &mut Vec<f32>,
    width: usize,
    height: usize,
    pad_color: [u8; 3],
    layout: TensorLayout,
    norm: TensorNorm,
) -> Result<LetterboxInfo> {
    let info = letterbox_into(
        src,
        scratch,
        width,
        height,
        &pad_color,
        Interpolation::Bilinear,
    )?;
    rgb_to_tensor_f32_into(scratch.as_view(), dst, layout, norm)?;
    Ok(info)
}
