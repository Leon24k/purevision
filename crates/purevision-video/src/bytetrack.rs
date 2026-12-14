//! Two-stage multi-object tracking (`ByteTrack`, Zhang et al., ECCV 2022).
//!
//! Unlike single-threshold SORT, [`ByteTracker`] associates high-confidence detections first and
//! then recovers occluded or blurred objects using low-confidence detections without letting
//! low-confidence false positives spawn new tracks.

use purevision_core::{Point2f, Result, VisionError};

use crate::nms::Detection;
use crate::tracker::{BBox, Kalman1, assign};

/// Configuration for [`ByteTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ByteTrackParams {
    /// Minimum score for first-stage (high-confidence) association.
    pub track_high_thresh: f32,
    /// Minimum score for second-stage (low-confidence occlusion recovery) association.
    pub track_low_thresh: f32,
    /// Minimum score for an unmatched high-confidence detection to initiate a new track.
    pub new_track_thresh: f32,
    /// Minimum `IoU` for first-stage matching (confirmed tracks vs high-confidence detections).
    pub match_thresh: f32,
    /// Minimum `IoU` for second-stage matching (remaining active tracks vs low-confidence detections).
    pub second_match_thresh: f32,
    /// Maximum frames a lost track is kept alive before being removed.
    pub max_age: u32,
    /// Matched frames required before a tentative track becomes confirmed.
    pub min_hits: u32,
    /// When `true`, tracks only match detections with the same `class_id`.
    pub class_aware: bool,
}

impl Default for ByteTrackParams {
    fn default() -> Self {
        Self {
            track_high_thresh: 0.5,
            track_low_thresh: 0.1,
            new_track_thresh: 0.6,
            match_thresh: 0.2,
            second_match_thresh: 0.5,
            max_age: 30,
            min_hits: 2,
            class_aware: true,
        }
    }
}

/// One tracked object emitted by [`ByteTracker`].
#[derive(Debug, Clone)]
pub struct ByteTrack {
    /// Unique, monotonically increasing identifier (starting at 1).
    pub id: u64,
    /// Kalman-filtered bounding box.
    pub bbox: BBox,
    /// Estimated center velocity in pixels per frame.
    pub velocity: Point2f,
    /// Confidence score of the most recent matched detection.
    pub score: f32,
    /// Class index of the tracked object.
    pub class_id: u32,
    /// Index of the matched detection in the last [`ByteTracker::update`] slice, if any.
    pub detection: Option<usize>,
    /// Total matched frames.
    pub hits: u32,
    /// Frames since creation.
    pub age: u32,
    /// Frames since last matched detection (`0` when matched this frame).
    pub time_since_update: u32,
    /// Whether this track has reached `min_hits` at least once.
    confirmed: bool,
    kf: [Kalman1; 4],
}

impl ByteTrack {
    fn new(id: u64, det: Detection, index: usize, min_hits: u32) -> Self {
        let c = det.bbox.center();
        let s = det.bbox.width.max(det.bbox.height).max(1.0);
        let kf = [c.x, c.y, det.bbox.width, det.bbox.height].map(|z| Kalman1::new(z, s));
        Self {
            id,
            bbox: det.bbox,
            velocity: Point2f::new(0.0, 0.0),
            score: det.score,
            class_id: det.class_id,
            detection: Some(index),
            hits: 1,
            age: 0,
            time_since_update: 0,
            confirmed: min_hits <= 1,
            kf,
        }
    }

    fn predict(&mut self) {
        let s = self.bbox.width.max(self.bbox.height).max(1.0);
        for k in &mut self.kf {
            k.predict(s);
        }
        self.age += 1;
        self.time_since_update += 1;
        self.detection = None;
        self.sync();
    }

    fn update(&mut self, det: Detection, index: usize, min_hits: u32) {
        let s = det.bbox.width.max(det.bbox.height).max(1.0);
        let c = det.bbox.center();
        for (k, z) in self
            .kf
            .iter_mut()
            .zip([c.x, c.y, det.bbox.width, det.bbox.height])
        {
            k.update(z, s);
        }
        self.hits += 1;
        if self.hits >= min_hits {
            self.confirmed = true;
        }
        self.score = det.score;
        self.class_id = det.class_id;
        self.time_since_update = 0;
        self.detection = Some(index);
        self.sync();
    }

    fn sync(&mut self) {
        let [cx, cy, w, h] = self.kf.map(|k| k.x[0]);
        self.bbox = BBox::from_center(Point2f::new(cx, cy), w.max(1.0), h.max(1.0));
        self.velocity = Point2f::new(self.kf[0].x[1], self.kf[1].x[1]);
    }
}

/// Two-stage `ByteTrack` multi-object tracker for ML object detectors (YOLO, RT-DETR, etc.).
///
/// ```
/// use purevision_video::{BBox, ByteTrackParams, ByteTracker, Detection};
///
/// let mut tracker = ByteTracker::new(ByteTrackParams::default())?;
/// for t in 0..8_u32 {
///     // Dip confidence during frames 4..=5 (partial occlusion): ByteTrack keeps ID 1 alive!
///     let score = if (4..=5).contains(&t) { 0.2 } else { 0.85 };
///     let det = Detection::new(BBox::new(10.0 + 3.0 * t as f32, 20.0, 30.0, 30.0), score, 0);
///     let active = tracker.update(&[det]);
///     if t >= 1 {
///         assert_eq!(active.len(), 1);
///         assert_eq!(active[0].id, 1);
///     }
/// }
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug, Clone)]
pub struct ByteTracker {
    params: ByteTrackParams,
    tracks: Vec<ByteTrack>,
    next_id: u64,
    frame_count: u64,
}

impl ByteTracker {
    /// Creates an empty [`ByteTracker`].
    pub fn new(params: ByteTrackParams) -> Result<Self> {
        let valid_prob = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
        if !valid_prob(params.track_high_thresh)
            || !valid_prob(params.track_low_thresh)
            || !valid_prob(params.new_track_thresh)
            || params.track_low_thresh > params.track_high_thresh
        {
            return Err(VisionError::InvalidParameter {
                name: "track_thresholds",
                reason: "require 0 <= low <= high <= 1 and 0 <= new_track_thresh <= 1",
            });
        }
        if !valid_prob(params.match_thresh) || !valid_prob(params.second_match_thresh) {
            return Err(VisionError::InvalidParameter {
                name: "match_thresh",
                reason: "must be finite and in 0.0..=1.0",
            });
        }
        Ok(Self {
            params,
            tracks: Vec::new(),
            next_id: 1,
            frame_count: 0,
        })
    }

    /// Advances the tracker by one frame and returns the confirmed tracks matched this frame.
    pub fn update(&mut self, detections: &[Detection]) -> Vec<ByteTrack> {
        self.frame_count += 1;

        // Track which confirmed tracks were actively matched on the previous frame (eligible for stage-2 low-score recovery).
        let was_active_prev: Vec<bool> = self
            .tracks
            .iter()
            .map(|t| t.confirmed && t.time_since_update == 0)
            .collect();

        for t in &mut self.tracks {
            t.predict();
        }

        // Partition valid detections into high-score and low-score pools.
        let mut high_dets = Vec::new();
        let mut low_dets = Vec::new();
        for (i, &d) in detections.iter().enumerate() {
            if !d.is_valid() {
                continue;
            }
            if d.score >= self.params.track_high_thresh {
                high_dets.push(i);
            } else if d.score >= self.params.track_low_thresh {
                low_dets.push(i);
            }
        }

        let confirmed_indices: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| self.tracks[i].confirmed)
            .collect();
        let tentative_indices: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| !self.tracks[i].confirmed)
            .collect();

        // Stage 1: confirmed tracks <-> high-score detections
        let (unmatched_confirmed, remaining_high) = self.match_subset(
            &confirmed_indices,
            &high_dets,
            detections,
            self.params.match_thresh,
        );

        // Stage 2: recently-active unmatched confirmed tracks <-> low-score detections (ByteTrack recovery)
        let stage2_tracks: Vec<usize> = unmatched_confirmed
            .into_iter()
            .filter(|&ti| was_active_prev[ti])
            .collect();
        let _ = self.match_subset(
            &stage2_tracks,
            &low_dets,
            detections,
            self.params.second_match_thresh,
        );

        // Stage 3: tentative (unconfirmed) tracks <-> remaining high-score detections
        let (_, leftover_high) = self.match_subset(
            &tentative_indices,
            &remaining_high,
            detections,
            self.params.match_thresh,
        );

        // Spawn new tracks from unmatched high-confidence detections >= new_track_thresh
        for det_idx in leftover_high {
            let det = detections[det_idx];
            if det.score >= self.params.new_track_thresh {
                self.tracks.push(ByteTrack::new(
                    self.next_id,
                    det,
                    det_idx,
                    self.params.min_hits,
                ));
                self.next_id += 1;
            }
        }

        // Prune expired tracks (tentative tracks expire immediately if missed; confirmed live up to max_age)
        let max_age = self.params.max_age;
        self.tracks.retain(|t| {
            if t.confirmed {
                t.time_since_update <= max_age
            } else {
                t.time_since_update == 0
            }
        });

        let warmup = self.frame_count <= u64::from(self.params.min_hits);
        self.tracks
            .iter()
            .filter(|t| t.time_since_update == 0 && (t.confirmed || warmup))
            .cloned()
            .collect()
    }

    fn match_subset(
        &mut self,
        track_indices: &[usize],
        det_indices: &[usize],
        detections: &[Detection],
        iou_thresh: f32,
    ) -> (Vec<usize>, Vec<usize>) {
        // Disallowed cross-class pairs receive a large finite sentinel cost so Hungarian skips them.
        const FORBIDDEN_COST: f64 = 1e6;

        let (nt, nd) = (track_indices.len(), det_indices.len());
        if nt == 0 || nd == 0 {
            return (track_indices.to_vec(), det_indices.to_vec());
        }

        let class_aware = self.params.class_aware;
        let mut cost = Vec::with_capacity(nt * nd);
        for &ti in track_indices {
            let t = &self.tracks[ti];
            for &di in det_indices {
                let d = detections[di];
                if class_aware && t.class_id != d.class_id {
                    cost.push(FORBIDDEN_COST);
                } else {
                    cost.push(1.0 - f64::from(t.bbox.iou(d.bbox)));
                }
            }
        }

        let assignment = assign(&cost, nt, nd);
        let mut det_used = vec![false; nd];
        let mut unmatched_tracks = Vec::new();

        for (r, opt_c) in assignment.into_iter().enumerate() {
            let ti = track_indices[r];
            let mut matched = false;
            if let Some(c) = opt_c {
                let di = det_indices[c];
                let det = detections[di];
                let class_ok = !class_aware || self.tracks[ti].class_id == det.class_id;
                if class_ok && self.tracks[ti].bbox.iou(det.bbox) >= iou_thresh {
                    self.tracks[ti].update(det, di, self.params.min_hits);
                    det_used[c] = true;
                    matched = true;
                }
            }
            if !matched {
                unmatched_tracks.push(ti);
            }
        }

        let unmatched_dets: Vec<usize> = det_indices
            .iter()
            .enumerate()
            .filter(|&(c, _)| !det_used[c])
            .map(|(_, &di)| di)
            .collect();

        (unmatched_tracks, unmatched_dets)
    }

    /// All currently live tracks (confirmed, tentative, and coasting).
    pub fn tracks(&self) -> &[ByteTrack] {
        &self.tracks
    }

    /// Clears all live tracks (IDs keep increasing).
    pub fn clear(&mut self) {
        self.tracks.clear();
    }
}
