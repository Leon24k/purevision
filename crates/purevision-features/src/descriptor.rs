//! Rotated 256-bit binary descriptors (BRIEF/rBRIEF foundation for ORB) and Hamming matching.

use purevision_core::{Gray8, ImageView, dispatch};

use crate::KeyPoint;

/// 256-bit binary feature descriptor (32 bytes, packed as four `u64` words for fast POPCNT Hamming distance).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BinaryDescriptor {
    /// Four 64-bit bitfield words.
    pub words: [u64; 4],
}

impl BinaryDescriptor {
    /// Computes the Hamming distance (`0..=256`) between two descriptors using hardware `POPCNT` when available.
    #[inline]
    pub const fn hamming_distance(self, other: Self) -> u32 {
        (self.words[0] ^ other.words[0]).count_ones()
            + (self.words[1] ^ other.words[1]).count_ones()
            + (self.words[2] ^ other.words[2]).count_ones()
            + (self.words[3] ^ other.words[3]).count_ones()
    }
}

/// A matched pair of feature indices with Hamming distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorMatch {
    /// Index in the query descriptor slice.
    pub query_idx: usize,
    /// Index in the train descriptor slice.
    pub train_idx: usize,
    /// Hamming distance between the descriptors (`0..=256`).
    pub distance: u32,
}

/// Estimates keypoint patch orientation in radians via the intensity centroid method (ORB `oFAST`).
pub fn estimate_orientation(src: ImageView<'_, Gray8>, x: usize, y: usize, radius: usize) -> f32 {
    let w = src.width();
    let h = src.height();
    if x < radius || y < radius || x + radius >= w || y + radius >= h {
        return 0.0;
    }

    let r = radius as isize;
    let r_sq = r * r;
    let mut m10 = 0.0_f32;
    let mut m01 = 0.0_f32;

    for dy in -r..=r {
        let row = src.row((y as isize + dy) as usize);
        for dx in -r..=r {
            if dx * dx + dy * dy <= r_sq {
                let intensity = f32::from(row[(x as isize + dx) as usize]);
                m10 += (dx as f32) * intensity;
                m01 += (dy as f32) * intensity;
            }
        }
    }

    m01.atan2(m10)
}

/// `v.round() as isize` (half away from zero) without the libm call baseline `x86_64` needs.
#[inline]
fn round(v: f32) -> isize {
    let r = (v.abs() + 0.5) as isize;
    if v < 0.0 { -r } else { r }
}

/// Computes deterministic rotated 256-bit binary descriptors around each valid keypoint.
///
/// Returns `(kept_keypoints, descriptors)` filtering out keypoints too close to image borders (`< 16 px`).
pub fn compute_rbrief_descriptors(
    src: ImageView<'_, Gray8>,
    keypoints: &[KeyPoint],
) -> (Vec<KeyPoint>, Vec<BinaryDescriptor>) {
    let w = src.width() as isize;
    let h = src.height() as isize;
    let margin = 16_isize;

    let mut kept = Vec::with_capacity(keypoints.len());
    let mut descs = Vec::with_capacity(keypoints.len());

    // Deterministic LCG sampling pattern in [-12, 12]
    let pattern = generate_pattern();

    for &kp in keypoints {
        let cx = kp.pt.x.round() as isize;
        let cy = kp.pt.y.round() as isize;
        if cx < margin || cy < margin || cx >= w - margin || cy >= h - margin {
            continue;
        }

        let angle = estimate_orientation(src, cx as usize, cy as usize, 7);
        let (sin_a, cos_a) = angle.sin_cos();

        let mut words = [0_u64; 4];
        for (bit, &(x1, y1, x2, y2)) in pattern.iter().enumerate() {
            let rx1 = round(f32::from(x1) * cos_a - f32::from(y1) * sin_a);
            let ry1 = round(f32::from(x1) * sin_a + f32::from(y1) * cos_a);
            let rx2 = round(f32::from(x2) * cos_a - f32::from(y2) * sin_a);
            let ry2 = round(f32::from(x2) * sin_a + f32::from(y2) * cos_a);

            let p1 = src.row((cy + ry1) as usize)[(cx + rx1) as usize];
            let p2 = src.row((cy + ry2) as usize)[(cx + rx2) as usize];

            if p1 < p2 {
                words[bit / 64] |= 1_u64 << (bit % 64);
            }
        }

        let mut oriented = kp;
        oriented.angle = angle;
        kept.push(oriented);
        descs.push(BinaryDescriptor { words });
    }

    (kept, descs)
}

/// Brute-force Hamming matcher with optional Lowe's ratio test and maximum distance cutoff.
pub fn match_hamming(
    query: &[BinaryDescriptor],
    train: &[BinaryDescriptor],
    max_distance: u32,
    ratio_test: Option<f32>,
) -> Vec<DescriptorMatch> {
    if query.is_empty() || train.is_empty() {
        return Vec::new();
    }

    let mut matches = Vec::new();
    for (qi, &qd) in query.iter().enumerate() {
        let mut best_dist = u32::MAX;
        let mut second_dist = u32::MAX;
        let mut best_idx = 0_usize;

        // Dispatched so `count_ones` becomes a `popcnt` instruction where the CPU has one.
        dispatch(|| {
            for (ti, &td) in train.iter().enumerate() {
                let d = qd.hamming_distance(td);
                if d < best_dist {
                    second_dist = best_dist;
                    best_dist = d;
                    best_idx = ti;
                } else if d < second_dist {
                    second_dist = d;
                }
            }
        });

        if best_dist > max_distance {
            continue;
        }

        if let Some(ratio) = ratio_test
            && train.len() >= 2
            && (best_dist as f32) >= ratio * (second_dist as f32)
        {
            continue;
        }

        matches.push(DescriptorMatch {
            query_idx: qi,
            train_idx: best_idx,
            distance: best_dist,
        });
    }

    matches.sort_by_key(|m| m.distance);
    matches
}

/// Brute-force Hamming matcher keeping only **mutual** best matches (query's best train descriptor
/// whose own best query is that same descriptor). Stricter than a ratio test, with no tuning knob.
pub fn match_hamming_cross_check(
    query: &[BinaryDescriptor],
    train: &[BinaryDescriptor],
    max_distance: u32,
) -> Vec<DescriptorMatch> {
    let best = |d: BinaryDescriptor, set: &[BinaryDescriptor]| {
        dispatch(|| {
            set.iter()
                .enumerate()
                .map(|(i, &o)| (d.hamming_distance(o), i))
                .min()
        })
    };
    let mut matches: Vec<DescriptorMatch> = query
        .iter()
        .enumerate()
        .filter_map(|(qi, &qd)| {
            let (distance, ti) = best(qd, train)?;
            let (_, back) = best(train[ti], query)?;
            (back == qi && distance <= max_distance).then_some(DescriptorMatch {
                query_idx: qi,
                train_idx: ti,
                distance,
            })
        })
        .collect();
    matches.sort_by_key(|m| m.distance);
    matches
}

fn generate_pattern() -> [(i8, i8, i8, i8); 256] {
    let mut pattern = [(0_i8, 0_i8, 0_i8, 0_i8); 256];
    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_coord = || -> i8 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let val = ((state >> 33) % 23) as i8; // 0..22 -> -11..11
        val - 11
    };

    for slot in &mut pattern {
        *slot = (next_coord(), next_coord(), next_coord(), next_coord());
    }
    pattern
}
