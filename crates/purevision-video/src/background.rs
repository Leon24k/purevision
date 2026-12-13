//! Per-pixel running-Gaussian background subtraction for static cameras.

use purevision_core::{Gray8, Image, ImageView, Result, VisionError, dispatch};

/// Parameters for [`BackgroundSubtractor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackgroundParams {
    /// Adaptation rate of background pixels per frame (`0..=1`); `0.01-0.05` typical.
    pub learning_rate: f32,
    /// A pixel is foreground when it deviates more than `threshold_sigma` standard deviations.
    pub threshold_sigma: f32,
    /// Variance assigned to every pixel by the first frame (intensity units squared).
    pub initial_variance: f32,
    /// Lower bound on the variance so that perfectly static pixels do not become hypersensitive.
    pub min_variance: f32,
    /// Foreground pixels adapt at `learning_rate * foreground_rate_factor`, so objects that stop
    /// moving are slowly absorbed into the background instead of leaving permanent ghosts.
    pub foreground_rate_factor: f32,
}

impl Default for BackgroundParams {
    fn default() -> Self {
        Self {
            learning_rate: 0.02,
            threshold_sigma: 3.0,
            initial_variance: 15.0 * 15.0,
            min_variance: 4.0 * 4.0,
            foreground_rate_factor: 0.1,
        }
    }
}

/// Adaptive background model (one Gaussian per pixel) producing a binary foreground mask.
///
/// ```
/// use purevision_core::{Gray8, Image};
/// use purevision_video::{BackgroundParams, BackgroundSubtractor};
///
/// let mut bg = BackgroundSubtractor::new(BackgroundParams::default())?;
/// let mut mask = Image::<Gray8>::new(8, 8)?;
/// let empty = Image::<Gray8>::from_vec(8, 8, vec![50; 64])?;
/// bg.apply(empty.as_view(), &mut mask)?;
///
/// let mut scene = empty.clone();
/// scene.row_mut(3)[3] = 250; // an object appears
/// bg.apply(scene.as_view(), &mut mask)?;
/// assert_eq!(mask.row(3)[3], 255);
/// assert_eq!(mask.row(0)[0], 0);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug, Clone)]
pub struct BackgroundSubtractor {
    params: BackgroundParams,
    width: usize,
    height: usize,
    /// Interleaved `(mean, variance)` per pixel; empty until the first frame.
    model: Vec<[f32; 2]>,
}

impl BackgroundSubtractor {
    /// Creates an empty model; the first frame passed to [`Self::apply`] initializes it.
    pub fn new(params: BackgroundParams) -> Result<Self> {
        let in_unit = |v: f32| (0.0..=1.0).contains(&v);
        if !in_unit(params.learning_rate) || !in_unit(params.foreground_rate_factor) {
            return Err(VisionError::InvalidParameter {
                name: "learning_rate",
                reason: "learning_rate and foreground_rate_factor must be in 0..=1",
            });
        }
        if !(params.threshold_sigma > 0.0 && params.min_variance > 0.0) {
            return Err(VisionError::InvalidParameter {
                name: "threshold_sigma",
                reason: "threshold_sigma and min_variance must be positive",
            });
        }
        Ok(Self {
            params,
            width: 0,
            height: 0,
            model: Vec::new(),
        })
    }

    /// Classifies `frame` into `mask` (`255` foreground, `0` background) and updates the model.
    ///
    /// A frame of a different size than the model restarts it (everything is background then).
    pub fn apply(&mut self, frame: ImageView<'_, Gray8>, mask: &mut Image<Gray8>) -> Result<()> {
        let (w, h) = (frame.width(), frame.height());
        if mask.width() != w || mask.height() != h {
            return Err(VisionError::DimensionMismatch {
                expected_w: w,
                expected_h: h,
                actual_w: mask.width(),
                actual_h: mask.height(),
            });
        }
        let p = self.params;
        if self.model.is_empty() || self.width != w || self.height != h {
            self.width = w;
            self.height = h;
            self.model.clear();
            for row in frame.rows() {
                let var = p.initial_variance.max(p.min_variance);
                self.model.extend(row.iter().map(|&v| [f32::from(v), var]));
            }
            for y in 0..h {
                mask.row_mut(y).fill(0);
            }
            return Ok(());
        }

        let k2 = p.threshold_sigma * p.threshold_sigma;
        let fg_rate = p.learning_rate * p.foreground_rate_factor;
        // ponytail: sequential, ~0.5 ms at 640x480; parallelize rows if it shows up in profiles.
        for (y, model_row) in self.model.chunks_exact_mut(w).enumerate() {
            let (src, dst) = (frame.row(y), mask.row_mut(y));
            dispatch(|| {
                for ((m, &v), out) in model_row.iter_mut().zip(src).zip(dst) {
                    let d = f32::from(v) - m[0];
                    let fg = d * d > k2 * m[1];
                    let a = if fg { fg_rate } else { p.learning_rate };
                    m[0] += a * d;
                    m[1] = (m[1] + a * (d * d - m[1])).max(p.min_variance);
                    *out = if fg { 255 } else { 0 };
                }
            });
        }
        Ok(())
    }

    /// Current background estimate (per-pixel mean), or `None` before the first frame.
    pub fn background(&self) -> Option<Image<Gray8>> {
        if self.model.is_empty() {
            return None;
        }
        let data = self
            .model
            .iter()
            .map(|m| m[0].round().clamp(0.0, 255.0) as u8)
            .collect();
        Image::from_vec(self.width, self.height, data).ok()
    }

    /// Forgets the model; the next frame re-initializes it.
    pub fn reset(&mut self) {
        self.model.clear();
    }
}
