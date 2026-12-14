//! Multi-object tracking by detection (SORT): constant-velocity Kalman filters, `IoU` cost, and
//! optimal (Hungarian) assignment.

use purevision_core::{Point2f, Rect, Result, VisionError};

/// Axis-aligned bounding box in sub-pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BBox {
    /// Left edge.
    pub x: f32,
    /// Top edge.
    pub y: f32,
    /// Width.
    pub width: f32,
    /// Height.
    pub height: f32,
}

impl BBox {
    /// Creates a box from its top-left corner and size.
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Creates a box from its center and size.
    pub fn from_center(center: Point2f, width: f32, height: f32) -> Self {
        Self::new(
            center.x - width / 2.0,
            center.y - height / 2.0,
            width,
            height,
        )
    }

    /// Creates a box from corner coordinates `[x1, y1, x2, y2]` (clamping negative extents to `0`).
    pub fn from_xyxy(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        Self::new(x1, y1, (x2 - x1).max(0.0), (y2 - y1).max(0.0))
    }

    /// Returns corner coordinates `[x1, y1, x2, y2]`.
    pub fn to_xyxy(self) -> [f32; 4] {
        [self.x, self.y, self.x + self.width, self.y + self.height]
    }

    /// Center point.
    pub fn center(self) -> Point2f {
        Point2f::new(self.x + self.width / 2.0, self.y + self.height / 2.0)
    }

    /// Area (zero for degenerate boxes).
    pub fn area(self) -> f32 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    /// Intersection over union in `0..=1`.
    ///
    /// ```
    /// use purevision_video::BBox;
    ///
    /// let a = BBox::new(0.0, 0.0, 10.0, 10.0);
    /// assert_eq!(a.iou(a), 1.0);
    /// assert_eq!(a.iou(BBox::new(5.0, 0.0, 10.0, 10.0)), 50.0 / 150.0);
    /// assert_eq!(a.iou(BBox::new(20.0, 0.0, 10.0, 10.0)), 0.0);
    /// ```
    pub fn iou(self, other: Self) -> f32 {
        let iw = (self.x + self.width).min(other.x + other.width) - self.x.max(other.x);
        let ih = (self.y + self.height).min(other.y + other.height) - self.y.max(other.y);
        if iw <= 0.0 || ih <= 0.0 {
            return 0.0;
        }
        let inter = iw * ih;
        let union = self.area() + other.area() - inter;
        if union > 0.0 { inter / union } else { 0.0 }
    }

    /// Generalized Intersection over Union (`GIoU`, Rezatofighi et al. 2019) in `-1.0..=1.0`.
    ///
    /// Unlike plain `IoU`, `GIoU` remains informative when two boxes do not overlap.
    pub fn giou(self, other: Self) -> f32 {
        let ax2 = self.x + self.width;
        let ay2 = self.y + self.height;
        let bx2 = other.x + other.width;
        let by2 = other.y + other.height;

        let iw = (ax2.min(bx2) - self.x.max(other.x)).max(0.0);
        let ih = (ay2.min(by2) - self.y.max(other.y)).max(0.0);
        let inter = iw * ih;
        let union = self.area() + other.area() - inter;
        let iou = if union > 0.0 { inter / union } else { 0.0 };

        let cw = (ax2.max(bx2) - self.x.min(other.x)).max(0.0);
        let ch = (ay2.max(by2) - self.y.min(other.y)).max(0.0);
        let enclose = cw * ch;
        if enclose > 0.0 {
            iou - (enclose - union) / enclose
        } else {
            iou
        }
    }
}

impl From<Rect> for BBox {
    fn from(r: Rect) -> Self {
        Self::new(r.x as f32, r.y as f32, r.width as f32, r.height as f32)
    }
}

/// Parameters for [`MultiObjectTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SortParams {
    /// Frames a track survives without a matching detection (coasting on its prediction).
    pub max_age: u32,
    /// Matches needed before a track is first reported (suppresses one-frame false positives).
    /// Once confirmed, a track is reported again as soon as it is re-acquired.
    pub min_hits: u32,
    /// Minimum `IoU` between a prediction and a detection for them to be associated.
    pub iou_threshold: f32,
}

impl Default for SortParams {
    fn default() -> Self {
        Self {
            max_age: 5,
            min_hits: 3,
            iou_threshold: 0.3,
        }
    }
}

/// One tracked object.
#[derive(Debug, Clone)]
pub struct Track {
    /// Unique, never reused identifier (starting at 1).
    pub id: u64,
    /// Filtered box (Kalman estimate after this frame's update or prediction).
    pub bbox: BBox,
    /// Estimated center velocity in pixels per frame.
    pub velocity: Point2f,
    /// Index of the detection matched in the last `update` call, if any.
    pub detection: Option<usize>,
    /// Total number of matched detections.
    pub hits: u32,
    /// Frames since the track was created.
    pub age: u32,
    /// Frames since the last matched detection (`0` when matched this frame).
    pub time_since_update: u32,
    /// Independent constant-velocity filters for center x, center y, width, height.
    kf: [Kalman1; 4],
}

impl Track {
    fn new(id: u64, det: BBox, index: usize) -> Self {
        let c = det.center();
        let s = scale(det);
        let kf = [c.x, c.y, det.width, det.height].map(|z| Kalman1::new(z, s));
        Self {
            id,
            bbox: det,
            velocity: Point2f::new(0.0, 0.0),
            detection: Some(index),
            hits: 1,
            age: 0,
            time_since_update: 0,
            kf,
        }
    }

    fn predict(&mut self) {
        let s = scale(self.bbox);
        for k in &mut self.kf {
            k.predict(s);
        }
        self.age += 1;
        self.time_since_update += 1;
        self.detection = None;
        self.sync();
    }

    fn update(&mut self, det: BBox, index: usize) {
        let s = scale(det);
        let c = det.center();
        for (k, z) in self.kf.iter_mut().zip([c.x, c.y, det.width, det.height]) {
            k.update(z, s);
        }
        self.hits += 1;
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

/// Noise scale: noise grows with object size (DeepSORT-style), at least one pixel.
fn scale(b: BBox) -> f32 {
    b.width.max(b.height).max(1.0)
}

/// 1-D constant-velocity Kalman filter (`[position, velocity]`, unit time step).
///
/// SORT's 7/8-D model has block-diagonal `F`, `H`, `Q`, `R` and starts with a diagonal `P`, so it
/// is exactly four independent 2-D filters; this keeps the math scalar.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Kalman1 {
    pub(crate) x: [f32; 2],
    p: [[f32; 2]; 2],
}

impl Kalman1 {
    pub(crate) fn new(z: f32, s: f32) -> Self {
        let pos = 0.1 * s;
        // Unknown initial velocity: large variance so the second measurement sets it.
        let vel = s;
        Self {
            x: [z, 0.0],
            p: [[pos * pos, 0.0], [0.0, vel * vel]],
        }
    }

    pub(crate) fn predict(&mut self, s: f32) {
        let (q_pos, q_vel) = ((0.05 * s).powi(2), (0.0125 * s).powi(2));
        let [[p00, p01], [_, p11]] = self.p;
        self.x[0] += self.x[1];
        let p01n = p01 + p11;
        self.p = [[p00 + 2.0 * p01 + p11 + q_pos, p01n], [p01n, p11 + q_vel]];
    }

    pub(crate) fn update(&mut self, z: f32, s: f32) {
        let r = (0.05 * s).powi(2) + 0.25;
        let [[p00, p01], [_, p11]] = self.p;
        let sv = p00 + r;
        let (k0, k1) = (p00 / sv, p01 / sv);
        let y = z - self.x[0];
        self.x[0] += k0 * y;
        self.x[1] += k1 * y;
        let p01n = (1.0 - k0) * p01;
        self.p = [[(1.0 - k0) * p00, p01n], [p01n, p11 - k1 * p01]];
    }
}

/// SORT multi-object tracker: feed it per-frame detections, get boxes with persistent IDs.
///
/// `IoU` association assumes objects move less than about half their size per frame; lower
/// `iou_threshold` (or detect at a higher frame rate) for fast, small objects.
///
/// ```
/// use purevision_video::{BBox, MultiObjectTracker, SortParams};
///
/// let mut tracker = MultiObjectTracker::new(SortParams::default())?;
/// let mut ids = Vec::new();
/// for t in 0..10 {
///     let det = BBox::new(10.0 + 3.0 * t as f32, 20.0, 30.0, 30.0);
///     for track in tracker.update(&[det]) {
///         ids.push(track.id);
///     }
/// }
/// assert!(ids.iter().all(|&id| id == 1));
/// # Ok::<(), purevision_core::VisionError>(())
/// ```
#[derive(Debug, Clone)]
pub struct MultiObjectTracker {
    params: SortParams,
    tracks: Vec<Track>,
    next_id: u64,
    frame_count: u64,
}

impl MultiObjectTracker {
    /// Creates an empty tracker.
    pub fn new(params: SortParams) -> Result<Self> {
        if !(0.0..1.0).contains(&params.iou_threshold) {
            return Err(VisionError::InvalidParameter {
                name: "iou_threshold",
                reason: "must be in 0..1",
            });
        }
        Ok(Self {
            params,
            tracks: Vec::new(),
            next_id: 1,
            frame_count: 0,
        })
    }

    /// Advances one frame with this frame's `detections` and returns the confirmed tracks that
    /// were matched in it. Detections with non-finite or non-positive size are ignored.
    pub fn update(&mut self, detections: &[BBox]) -> Vec<Track> {
        self.frame_count += 1;
        for t in &mut self.tracks {
            t.predict();
        }

        let valid: Vec<usize> = (0..detections.len())
            .filter(|&i| {
                let d = detections[i];
                [d.x, d.y, d.width, d.height].iter().all(|v| v.is_finite())
                    && d.width > 0.0
                    && d.height > 0.0
            })
            .collect();
        let (nt, nd) = (self.tracks.len(), valid.len());
        let mut det_used = vec![false; nd];
        if nt > 0 && nd > 0 {
            let cost: Vec<f64> = self
                .tracks
                .iter()
                .flat_map(|t| {
                    valid
                        .iter()
                        .map(|&i| 1.0 - f64::from(t.bbox.iou(detections[i])))
                })
                .collect();
            for (ti, di) in assign(&cost, nt, nd).into_iter().enumerate() {
                let Some(di) = di else { continue };
                let index = valid[di];
                if self.tracks[ti].bbox.iou(detections[index]) >= self.params.iou_threshold {
                    self.tracks[ti].update(detections[index], index);
                    det_used[di] = true;
                }
            }
        }
        for (di, &index) in valid.iter().enumerate() {
            if !det_used[di] {
                self.tracks
                    .push(Track::new(self.next_id, detections[index], index));
                self.next_id += 1;
            }
        }
        let max_age = self.params.max_age;
        self.tracks.retain(|t| t.time_since_update <= max_age);

        let warmup = self.frame_count <= u64::from(self.params.min_hits);
        self.tracks
            .iter()
            .filter(|t| t.time_since_update == 0 && (t.hits >= self.params.min_hits || warmup))
            .cloned()
            .collect()
    }

    /// All live tracks, including unconfirmed and coasting ones.
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Removes every track (IDs keep increasing).
    pub fn clear(&mut self) {
        self.tracks.clear();
    }
}

/// Minimum-cost assignment for a row-major `rows x cols` matrix (Hungarian / Kuhn-Munkres with
/// potentials, `O(n^2 m)`). Returns the assigned column of each row (`None` if rows > cols and the
/// row is left out).
pub(crate) fn assign(cost: &[f64], rows: usize, cols: usize) -> Vec<Option<usize>> {
    debug_assert_eq!(cost.len(), rows * cols);
    if rows > cols {
        let t: Vec<f64> = (0..cols)
            .flat_map(|c| (0..rows).map(move |r| cost[r * cols + c]))
            .collect();
        let mut out = vec![None; rows];
        for (c, r) in assign(&t, cols, rows).into_iter().enumerate() {
            if let Some(r) = r {
                out[r] = Some(c);
            }
        }
        return out;
    }
    // 1-based potentials formulation (rows <= cols); p[j] = row assigned to column j.
    let (n, m) = (rows, cols);
    let (mut u, mut v) = (vec![0.0; n + 1], vec![0.0; m + 1]);
    let (mut p, mut way) = (vec![0_usize; m + 1], vec![0_usize; m + 1]);
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let (mut delta, mut j1) = (f64::INFINITY, 0);
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[(i0 - 1) * m + j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![None; n];
    for j in 1..=m {
        if p[j] != 0 {
            out[p[j] - 1] = Some(j - 1);
        }
    }
    out
}
