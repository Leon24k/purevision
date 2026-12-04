//! Pure-Rust feature detection (FAST-9, Shi-Tomasi) and rotated binary descriptor matching.

pub mod descriptor;
pub mod fast;
pub mod keypoint;
pub mod shi_tomasi;

pub use descriptor::{
    BinaryDescriptor, DescriptorMatch, compute_rbrief_descriptors, estimate_orientation,
    match_hamming,
};
pub use fast::detect_fast;
pub use keypoint::KeyPoint;
pub use shi_tomasi::{ShiTomasiParams, good_features_to_track};

#[cfg(test)]
mod tests {
    use purevision_core::{Gray8, Image};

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
        assert!(!kept.is_empty());

        let matches = match_hamming(&descs, &descs, 10, None);
        assert_eq!(matches.len(), descs.len());
        assert!(matches.iter().all(|m| m.distance == 0));
    }
}
