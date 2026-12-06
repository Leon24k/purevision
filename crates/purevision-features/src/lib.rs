//! Pure-Rust feature detection (FAST-9, Shi-Tomasi, multi-scale ORB) and binary descriptor matching.

pub mod descriptor;
pub mod fast;
pub mod keypoint;
pub mod orb;
pub mod shi_tomasi;

pub use descriptor::{
    BinaryDescriptor, DescriptorMatch, compute_rbrief_descriptors, estimate_orientation,
    match_hamming,
};
pub use fast::detect_fast;
pub use keypoint::KeyPoint;
pub use orb::{OrbParams, detect_and_compute_orb};
pub use shi_tomasi::{ShiTomasiParams, good_features_to_track};

#[cfg(test)]
mod tests {
    use purevision_core::{Gray8, Image, Point2f, Rect};
    use purevision_imgproc::gaussian_blur;

    use super::*;

    fn checkerboard(size: usize, tile: usize) -> Image<Gray8> {
        let mut img = Image::<Gray8>::new(size, size).unwrap();
        for y in 0..size {
            for x in 0..size {
                let dark = ((x / tile) + (y / tile)).is_multiple_of(2);
                img.row_mut(y)[x] = if dark { 20 } else { 235 };
            }
        }
        img
    }

    #[test]
    fn fast_and_shi_tomasi_find_corners() {
        // Bright square produces 4 crisp L-corners ideal for FAST-9
        let mut square = Image::<Gray8>::new(64, 64).unwrap();
        for y in 16..48 {
            for x in 16..48 {
                square.row_mut(y)[x] = 240;
            }
        }
        let fast_kps = detect_fast(square.as_view(), 40, true).unwrap();
        assert!(
            fast_kps.len() >= 4,
            "expected at least 4 FAST corners on square, got {}",
            fast_kps.len()
        );

        let img = checkerboard(64, 16);
        let st_kps = good_features_to_track(img.as_view(), ShiTomasiParams::default()).unwrap();
        assert!(
            st_kps.len() >= 4,
            "expected Shi-Tomasi corners on checkerboard, got {}",
            st_kps.len()
        );
    }

    #[test]
    fn rbrief_self_match_has_zero_hamming_distance() {
        let img = checkerboard(80, 16);
        let kps = good_features_to_track(img.as_view(), ShiTomasiParams::default()).unwrap();
        let (kept, descs) = compute_rbrief_descriptors(img.as_view(), &kps);
        assert!(
            kept.len() >= 4,
            "expected checkerboard corners, got {}",
            kept.len()
        );

        let matches = match_hamming(&descs, &descs, 10, None);
        assert_eq!(matches.len(), descs.len());
        assert!(matches.iter().all(|m| m.distance == 0));
    }

    /// Deterministic scene of random overlapping rectangles (non-repetitive texture), lightly blurred.
    fn random_rects(n: usize, seed: u32) -> Image<Gray8> {
        let mut img = Image::<Gray8>::new(n, n).unwrap();
        img.fill(&[128]);
        let mut state = seed;
        let mut rand = |m: usize| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as usize % m
        };
        for _ in 0..60 {
            let (x, y, w, h, v) = (rand(n), rand(n), 6 + rand(30), 6 + rand(30), rand(256));
            for yy in y..(y + h).min(n) {
                for xx in x..(x + w).min(n) {
                    img.row_mut(yy)[xx] = v as u8;
                }
            }
        }
        gaussian_blur(img.as_view(), 0.8).unwrap()
    }

    /// Fraction of matches whose keypoints agree with the known geometric mapping `f`.
    fn inlier_ratio(
        a: &[KeyPoint],
        b: &[KeyPoint],
        matches: &[DescriptorMatch],
        f: impl Fn(Point2f) -> Point2f,
    ) -> f32 {
        let ok = matches
            .iter()
            .filter(|m| f(a[m.query_idx].pt).distance(b[m.train_idx].pt) < 3.0)
            .count();
        ok as f32 / matches.len() as f32
    }

    #[test]
    fn orb_matches_survive_translation_and_rotation() {
        let n = 240;
        let base = random_rects(n, 7);
        let (ka, da) = detect_and_compute_orb(base.as_view(), OrbParams::default()).unwrap();
        assert!(ka.len() > 100, "too few ORB features: {}", ka.len());
        assert!(
            ka.iter().any(|k| k.octave > 0),
            "expected multi-scale keypoints"
        );

        // Translation by (9, 5).
        let mut shifted = Image::<Gray8>::new(n, n).unwrap();
        shifted.fill(&[128]);
        for y in 5..n {
            for x in 9..n {
                shifted.row_mut(y)[x] = base.row(y - 5)[x - 9];
            }
        }
        let (kb, db) = detect_and_compute_orb(shifted.as_view(), OrbParams::default()).unwrap();
        let m = match_hamming(&da, &db, 64, Some(0.8));
        assert!(m.len() > 50, "translation: too few matches {}", m.len());
        let r = inlier_ratio(&ka, &kb, &m, |p| Point2f::new(p.x + 9.0, p.y + 5.0));
        assert!(r > 0.9, "translation inlier ratio {r}");

        // Rotation by 90 degrees: (x, y) -> (n - 1 - y, x).
        let mut rotated = Image::<Gray8>::new(n, n).unwrap();
        for y in 0..n {
            for x in 0..n {
                rotated.row_mut(x)[n - 1 - y] = base.row(y)[x];
            }
        }
        let (kc, dc) = detect_and_compute_orb(rotated.as_view(), OrbParams::default()).unwrap();
        let m = match_hamming(&da, &dc, 64, Some(0.8));
        assert!(m.len() > 30, "rotation: too few matches {}", m.len());
        let r = inlier_ratio(&ka, &kc, &m, |p| Point2f::new((n - 1) as f32 - p.y, p.x));
        assert!(r > 0.8, "rotation inlier ratio {r}");
    }

    #[test]
    fn detectors_work_on_strided_roi_views() {
        let mut big = Image::<Gray8>::new_aligned(150, 150, 64).unwrap();
        let scene = random_rects(150, 3);
        for y in 0..150 {
            big.row_mut(y).copy_from_slice(scene.row(y));
        }
        let roi = big.as_view().subview(Rect::new(11, 13, 120, 110)).unwrap();
        let packed = roi.to_owned_image();
        assert_eq!(
            detect_fast(roi, 20, true).unwrap(),
            detect_fast(packed.as_view(), 20, true).unwrap()
        );
        let p = ShiTomasiParams::default();
        assert_eq!(
            good_features_to_track(roi, p).unwrap(),
            good_features_to_track(packed.as_view(), p).unwrap()
        );
        let (k1, d1) = detect_and_compute_orb(roi, OrbParams::default()).unwrap();
        let (k2, d2) = detect_and_compute_orb(packed.as_view(), OrbParams::default()).unwrap();
        assert_eq!((k1, d1), (k2, d2));
    }
}
