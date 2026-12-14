//! Object detection post-processing: [`Detection`], greedy Non-Maximum Suppression (`nms`,
//! `class_aware_nms`), and `Soft-NMS` (linear and Gaussian score decay).

use purevision_core::{Result, VisionError};

use crate::BBox;

/// A single object detector prediction (bounding box, confidence score, and class index).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// Predicted axis-aligned bounding box.
    pub bbox: BBox,
    /// Confidence score (typically in `0.0..=1.0`).
    pub score: f32,
    /// Class index emitted by the detector.
    pub class_id: u32,
}

impl Detection {
    /// Creates a new [`Detection`].
    pub const fn new(bbox: BBox, score: f32, class_id: u32) -> Self {
        Self {
            bbox,
            score,
            class_id,
        }
    }

    /// Returns `true` when all coordinates and `score` are finite and width/height are positive.
    #[inline]
    pub fn is_valid(self) -> bool {
        self.score.is_finite()
            && self.bbox.x.is_finite()
            && self.bbox.y.is_finite()
            && self.bbox.width.is_finite()
            && self.bbox.height.is_finite()
            && self.bbox.width > 0.0
            && self.bbox.height > 0.0
    }
}

/// Score decay rule for [`soft_nms`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum SoftNmsMethod {
    /// Linear decay: when `iou >= iou_threshold`, `score *= 1.0 - iou`.
    Linear {
        /// Overlap threshold above which scores decay linearly.
        iou_threshold: f32,
    },
    /// Gaussian decay: `score *= exp(-(iou * iou) / sigma)`.
    Gaussian {
        /// Decay bandwidth (`sigma > 0.0`, commonly `0.5`).
        sigma: f32,
    },
}

/// Class-agnostic greedy Non-Maximum Suppression.
///
/// Returns the indices of surviving detections in descending score order. Detections with invalid
/// boxes, non-finite scores, or `score < score_threshold` are ignored.
///
/// ```
/// use purevision_video::{BBox, Detection, nms};
///
/// let dets = [
///     Detection::new(BBox::new(10.0, 10.0, 40.0, 40.0), 0.9, 0),
///     Detection::new(BBox::new(12.0, 12.0, 40.0, 40.0), 0.75, 0), // overlaps strongly
///     Detection::new(BBox::new(100.0, 100.0, 30.0, 30.0), 0.8, 1),
/// ];
/// let keep = nms(&dets, 0.5, 0.25)?;
/// assert_eq!(keep, vec![0, 2]);
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
pub fn nms(
    detections: &[Detection],
    iou_threshold: f32,
    score_threshold: f32,
) -> Result<Vec<usize>> {
    nms_impl(detections, iou_threshold, score_threshold, false)
}

/// Class-aware greedy Non-Maximum Suppression (only suppresses boxes with the same `class_id`).
///
/// Matches standard YOLO / `torchvision.ops.batched_nms` post-processing.
pub fn class_aware_nms(
    detections: &[Detection],
    iou_threshold: f32,
    score_threshold: f32,
) -> Result<Vec<usize>> {
    nms_impl(detections, iou_threshold, score_threshold, true)
}

fn nms_impl(
    detections: &[Detection],
    iou_threshold: f32,
    score_threshold: f32,
    class_aware: bool,
) -> Result<Vec<usize>> {
    if !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
        return Err(VisionError::InvalidParameter {
            name: "iou_threshold",
            reason: "must be finite and in 0.0..=1.0",
        });
    }
    if !score_threshold.is_finite() {
        return Err(VisionError::InvalidParameter {
            name: "score_threshold",
            reason: "must be finite",
        });
    }

    let mut order: Vec<usize> = detections
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_valid() && d.score >= score_threshold)
        .map(|(i, _)| i)
        .collect();
    order.sort_by(|&a, &b| {
        detections[b]
            .score
            .total_cmp(&detections[a].score)
            .then_with(|| a.cmp(&b))
    });

    let mut suppressed = vec![false; order.len()];
    let mut keep = Vec::with_capacity(order.len());

    for i in 0..order.len() {
        if suppressed[i] {
            continue;
        }
        let idx_i = order[i];
        keep.push(idx_i);
        let det_i = detections[idx_i];

        for j in (i + 1)..order.len() {
            if suppressed[j] {
                continue;
            }
            let det_j = detections[order[j]];
            if class_aware && det_j.class_id != det_i.class_id {
                continue;
            }
            if det_i.bbox.iou(det_j.bbox) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }

    Ok(keep)
}

/// `Soft-NMS` (Bodla et al., ICCV 2017): decays overlapping detection scores smoothly instead of
/// hard-dropping crowded objects.
///
/// Returns `(original_index, decayed_score)` pairs above `score_threshold`, sorted by decayed score
/// descending. Only boxes of the same `class_id` decay one another.
pub fn soft_nms(
    detections: &[Detection],
    method: SoftNmsMethod,
    score_threshold: f32,
) -> Result<Vec<(usize, f32)>> {
    if !score_threshold.is_finite() {
        return Err(VisionError::InvalidParameter {
            name: "score_threshold",
            reason: "must be finite",
        });
    }
    match method {
        SoftNmsMethod::Linear { iou_threshold } => {
            if !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
                return Err(VisionError::InvalidParameter {
                    name: "iou_threshold",
                    reason: "must be finite and in 0.0..=1.0",
                });
            }
        }
        SoftNmsMethod::Gaussian { sigma } => {
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(VisionError::InvalidParameter {
                    name: "sigma",
                    reason: "must be finite and > 0.0",
                });
            }
        }
    }

    let mut pool: Vec<(usize, f32)> = detections
        .iter()
        .enumerate()
        .filter(|(_, d)| d.is_valid() && d.score >= score_threshold)
        .map(|(i, d)| (i, d.score))
        .collect();

    let mut out = Vec::with_capacity(pool.len());

    while !pool.is_empty() {
        let mut best_pos = 0;
        for i in 1..pool.len() {
            if pool[i].1 > pool[best_pos].1 {
                best_pos = i;
            }
        }
        let (best_idx, best_score) = pool.swap_remove(best_pos);
        if best_score < score_threshold {
            break;
        }
        out.push((best_idx, best_score));
        let best_det = detections[best_idx];

        let mut i = 0;
        while i < pool.len() {
            let (idx, ref mut sc) = pool[i];
            let d = detections[idx];
            if d.class_id == best_det.class_id {
                let iou = best_det.bbox.iou(d.bbox);
                if iou > 0.0 {
                    let weight = match method {
                        SoftNmsMethod::Linear { iou_threshold } => {
                            if iou >= iou_threshold {
                                1.0 - iou
                            } else {
                                1.0
                            }
                        }
                        SoftNmsMethod::Gaussian { sigma } => (-(iou * iou) / sigma).exp(),
                    };
                    *sc *= weight;
                }
            }
            if *sc < score_threshold {
                pool.swap_remove(i);
            } else {
                i += 1;
            }
        }
    }

    Ok(out)
}
