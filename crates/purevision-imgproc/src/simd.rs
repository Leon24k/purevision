//! Portable SIMD row kernels powered by `pulp` (with automatic scalar fallback).
#![allow(clippy::inline_always)]

#[cfg(feature = "simd")]
use pulp::{Arch, Simd, WithSimd};

/// Minimum pixel count before engaging Rayon row parallelism.
pub const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

/// Accumulates `acc[i] += src[i] * weight` across a row using runtime-dispatched SIMD FMA.
#[inline]
pub fn weighted_add_row_f32(acc: &mut [f32], src: &[f32], weight: f32) {
    debug_assert_eq!(acc.len(), src.len());

    #[cfg(feature = "simd")]
    {
        struct WeightedAdd<'a> {
            acc: &'a mut [f32],
            src: &'a [f32],
            weight: f32,
        }

        impl WithSimd for WeightedAdd<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let (acc_head, acc_tail) = S::as_mut_simd_f32s(self.acc);
                let (src_head, src_tail) = S::as_simd_f32s(self.src);
                let w = simd.splat_f32s(self.weight);

                for (a, &s) in acc_head.iter_mut().zip(src_head.iter()) {
                    *a = simd.mul_add_f32s(s, w, *a);
                }
                for (a, &s) in acc_tail.iter_mut().zip(src_tail.iter()) {
                    *a += s * self.weight;
                }
            }
        }

        Arch::new().dispatch(WeightedAdd { acc, src, weight });
    }

    #[cfg(not(feature = "simd"))]
    {
        for (a, &s) in acc.iter_mut().zip(src.iter()) {
            *a += s * weight;
        }
    }
}

/// Computes `mag[i] = sqrt(gx[i]^2 + gy[i]^2)` across a row using runtime-dispatched SIMD.
#[inline]
pub fn gradient_magnitude_row_f32(gx: &[f32], gy: &[f32], mag: &mut [f32]) {
    debug_assert_eq!(gx.len(), gy.len());
    debug_assert_eq!(gx.len(), mag.len());

    #[cfg(feature = "simd")]
    {
        struct GradMag<'a> {
            gx: &'a [f32],
            gy: &'a [f32],
            mag: &'a mut [f32],
        }

        impl WithSimd for GradMag<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let (gx_h, gx_t) = S::as_simd_f32s(self.gx);
                let (gy_h, gy_t) = S::as_simd_f32s(self.gy);
                let (m_h, m_t) = S::as_mut_simd_f32s(self.mag);

                for ((&x, &y), m) in gx_h.iter().zip(gy_h.iter()).zip(m_h.iter_mut()) {
                    let sq = simd.mul_add_f32s(x, x, simd.mul_f32s(y, y));
                    *m = simd.sqrt_f32s(sq);
                }
                for ((&x, &y), m) in gx_t.iter().zip(gy_t.iter()).zip(m_t.iter_mut()) {
                    *m = (x * x + y * y).sqrt();
                }
            }
        }

        Arch::new().dispatch(GradMag { gx, gy, mag });
    }

    #[cfg(not(feature = "simd"))]
    {
        for ((&x, &y), m) in gx.iter().zip(gy.iter()).zip(mag.iter_mut()) {
            *m = (x * x + y * y).sqrt();
        }
    }
}

/// Converts a row of `u8` values to `f32` and scales by `scale`.
#[inline]
pub fn u8_to_f32_scaled_row(src: &[u8], dst: &mut [f32], scale: f32) {
    debug_assert_eq!(src.len(), dst.len());

    for (&s, d) in src.iter().zip(dst.iter_mut()) {
        *d = f32::from(s);
    }

    if (scale - 1.0).abs() <= f32::EPSILON {
        return;
    }

    #[cfg(feature = "simd")]
    {
        struct ScaleRow<'a> {
            dst: &'a mut [f32],
            scale: f32,
        }

        impl WithSimd for ScaleRow<'_> {
            type Output = ();

            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
                let (head, tail) = S::as_mut_simd_f32s(self.dst);
                let factor = simd.splat_f32s(self.scale);
                for v in head {
                    *v = simd.mul_f32s(*v, factor);
                }
                for v in tail {
                    *v *= self.scale;
                }
            }
        }

        Arch::new().dispatch(ScaleRow { dst, scale });
    }

    #[cfg(not(feature = "simd"))]
    {
        for v in dst.iter_mut() {
            *v *= scale;
        }
    }
}
