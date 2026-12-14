//! Pure-Rust feature detection (FAST-9, Shi-Tomasi, multi-scale ORB) and binary descriptor matching.

pub mod descriptor;
pub mod fast;
pub mod hog;
pub mod homography;
pub mod keypoint;
pub mod orb;
pub mod shi_tomasi;

pub use descriptor::{
    BinaryDescriptor, DescriptorMatch, compute_rbrief_descriptors, estimate_orientation,
    match_hamming, match_hamming_cross_check,
};
pub use fast::detect_fast;
pub use hog::{HogDescriptor, HogParams, extract_hog};
pub use homography::{HomographyEstimate, RansacParams, find_homography, refine_homography_lm};
pub use keypoint::KeyPoint;
pub use orb::{OrbParams, detect_and_compute_orb};
pub use shi_tomasi::{ShiTomasiParams, good_features_to_track};

#[cfg(test)]
mod tests {
    use purevision_core::{Gray8, Homography, Image, Point2f, Rect};
    use purevision_imgproc::{Interpolation, gaussian_blur, warp_perspective};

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

    #[test]
    fn ransac_recovers_homography_despite_outliers() {
        let truth =
            Homography::from_rows([[0.95, -0.2, 40.0], [0.15, 1.05, -12.0], [2e-4, -1e-4, 1.0]]);
        let mut state = 99_u32;
        let mut rnd = |m: f32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 24) as f32 * m
        };
        let src: Vec<Point2f> = (0..100)
            .map(|_| Point2f::new(rnd(640.0), rnd(480.0)))
            .collect();
        let mut dst: Vec<Point2f> = src.iter().map(|&p| truth.apply(p).unwrap()).collect();
        // 35% gross outliers, small noise on the rest.
        for (i, d) in dst.iter_mut().enumerate() {
            if i % 3 == 0 {
                *d = Point2f::new(rnd(640.0), rnd(480.0));
            } else {
                d.x += rnd(0.6) - 0.3;
                d.y += rnd(0.6) - 0.3;
            }
        }
        let est = find_homography(&src, &dst, RansacParams::default())
            .unwrap()
            .expect("model");
        assert!(est.inlier_count >= 66, "inliers {}", est.inlier_count);
        for (i, &inl) in est.inliers.iter().enumerate() {
            if i % 3 != 0 {
                assert!(inl, "true inlier {i} rejected");
            }
        }
        for p in [Point2f::new(10.0, 10.0), Point2f::new(600.0, 400.0)] {
            let (a, b) = (est.homography.apply(p).unwrap(), truth.apply(p).unwrap());
            assert!(a.distance(b) < 1.0, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn homography_rejects_bad_input() {
        let line: Vec<Point2f> = (0..10)
            .map(|i| Point2f::new(i as f32, 2.0 * i as f32))
            .collect();
        assert!(
            find_homography(&line, &line, RansacParams::default())
                .unwrap()
                .is_none()
        );
        assert!(
            find_homography(&line[..3], &line[..3], RansacParams::default())
                .unwrap()
                .is_none()
        );
        assert!(find_homography(&line, &line[..5], RansacParams::default()).is_err());
    }

    #[test]
    fn orb_cross_check_and_ransac_recover_image_warp() {
        let n = 320;
        let scene = random_rects(n, 11);
        let truth =
            Homography::from_rows([[0.9, 0.12, 20.0], [-0.1, 0.92, 30.0], [1.5e-4, 1e-4, 1.0]]);
        let warped =
            warp_perspective(scene.as_view(), n, n, &truth, Interpolation::Bilinear).unwrap();
        let (ka, da) = detect_and_compute_orb(scene.as_view(), OrbParams::default()).unwrap();
        let (kb, db) = detect_and_compute_orb(warped.as_view(), OrbParams::default()).unwrap();
        let m = match_hamming_cross_check(&da, &db, 64);
        assert!(m.len() > 60, "matches {}", m.len());
        let src: Vec<Point2f> = m.iter().map(|x| ka[x.query_idx].pt).collect();
        let dst: Vec<Point2f> = m.iter().map(|x| kb[x.train_idx].pt).collect();
        let est = find_homography(&src, &dst, RansacParams::default())
            .unwrap()
            .expect("model");
        assert!(
            est.inlier_count * 2 > m.len(),
            "{} / {}",
            est.inlier_count,
            m.len()
        );
        for p in [Point2f::new(80.0, 80.0), Point2f::new(240.0, 200.0)] {
            let (a, b) = (est.homography.apply(p).unwrap(), truth.apply(p).unwrap());
            assert!(a.distance(b) < 2.0, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn lm_refinement_improves_perturbed_homography() {
        let truth = Homography::from_rows([
            [0.92, -0.18, 35.0],
            [0.14, 1.04, -10.0],
            [2.5e-4, -1.5e-4, 1.0],
        ]);
        let src: Vec<Point2f> = (0..40)
            .map(|i| Point2f::new((i % 8) as f32 * 70.0 + 20.0, (i / 8) as f32 * 80.0 + 20.0))
            .collect();
        let dst: Vec<Point2f> = src.iter().map(|&p| truth.apply(p).unwrap()).collect();

        // Perturb truth significantly so LM has real geometric error to eliminate.
        let perturbed = Homography::from_rows([
            [0.90, -0.16, 39.0],
            [0.12, 1.01, -6.0],
            [2.0e-4, -1.0e-4, 1.0],
        ]);
        let err = |h: &Homography| -> f64 {
            src.iter()
                .zip(&dst)
                .map(|(&s, &d)| {
                    let p = h.apply(s).unwrap();
                    f64::from(p.distance_sq(d))
                })
                .sum()
        };
        let before = err(&perturbed);
        let refined = refine_homography_lm(&perturbed, &src, &dst, 15);
        let after = err(&refined);
        assert!(
            before > 100.0 && after < 1e-4,
            "before={before}, after={after}"
        );
    }

    #[test]
    fn hog_descriptor_orientation_sensitivity_and_roi() {
        let mut vert = Image::<Gray8>::new(64, 64).unwrap();
        let mut horiz = Image::<Gray8>::new(64, 64).unwrap();
        for y in 0..64 {
            for x in 0..64 {
                vert.row_mut(y)[x] = if (x / 8) % 2 == 0 { 30 } else { 220 };
                horiz.row_mut(y)[x] = if (y / 8) % 2 == 0 { 30 } else { 220 };
            }
        }
        let hv = extract_hog(vert.as_view(), HogParams::default()).unwrap();
        let hh = extract_hog(horiz.as_view(), HogParams::default()).unwrap();
        assert_eq!(hv.values.len(), 7 * 7 * 36);
        assert!((hv.cosine_similarity(&hv).unwrap() - 1.0).abs() < 1e-5);
        assert!(hv.cosine_similarity(&hh).unwrap() < 0.2);

        // Strided ROI consistency
        let mut big = Image::<Gray8>::new_aligned(90, 90, 64).unwrap();
        for y in 0..64 {
            big.row_mut(y + 10)[12..76].copy_from_slice(vert.row(y));
        }
        let roi = big.as_view().subview(Rect::new(12, 10, 64, 64)).unwrap();
        assert_eq!(extract_hog(roi, HogParams::default()).unwrap(), hv);
    }
}
