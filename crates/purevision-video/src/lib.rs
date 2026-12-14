//! Real-time video processing for `purevision`: sparse optical flow, background subtraction,
//! multi-object tracking, and pipeline telemetry.

pub mod background;
pub mod bytetrack;
pub mod fps;
pub mod nms;
pub mod optical_flow;
pub mod tracker;

pub use background::{BackgroundParams, BackgroundSubtractor};
pub use bytetrack::{ByteTrack, ByteTrackParams, ByteTracker};
pub use fps::FpsMeter;
pub use nms::{Detection, SoftNmsMethod, class_aware_nms, nms, soft_nms};
pub use optical_flow::{
    FlowPoint, LkParams, calc_optical_flow_pyr_lk, calc_optical_flow_pyr_lk_from_pyramids,
};
pub use tracker::{BBox, MultiObjectTracker, SortParams, Track};

#[cfg(test)]
mod tests {
    use purevision_core::{Gray8, Image, Point2f, Rect};
    use purevision_imgproc::build_gaussian_pyramid;

    use super::*;

    fn draw_textured_square(w: usize, h: usize, cx: i32, cy: i32) -> Image<Gray8> {
        let mut img = Image::<Gray8>::new(w, h).unwrap();
        for y in 0..h {
            for x in 0..w {
                let dx = x as i32 - cx;
                let dy = y as i32 - cy;
                // Smooth textured Gaussian-like blob + checkerboard modulation for crisp gradients
                let r2 = (dx * dx + dy * dy) as f32;
                let env = (-r2 / 180.0).exp();
                let tex = 0.5 + 0.5 * ((dx as f32) * 0.45).cos() * ((dy as f32) * 0.45).cos();
                img.row_mut(y)[x] = (20.0 + 220.0 * env * tex).clamp(0.0, 255.0) as u8;
            }
        }
        img
    }

    #[test]
    fn pyramidal_lk_recovers_known_translation() {
        let prev = draw_textured_square(128, 128, 60, 60);
        let next = draw_textured_square(128, 128, 65, 57); // shift (+5, -3)

        let pts = [Point2f::new(60.0, 60.0), Point2f::new(56.0, 62.0)];
        let flow = calc_optical_flow_pyr_lk(
            prev.as_view(),
            next.as_view(),
            &pts,
            LkParams {
                win_radius: 9,
                pyramid_levels: 3,
                ..LkParams::default()
            },
        )
        .unwrap();

        for fp in flow {
            assert!(fp.status, "expected successful track");
            let dx = fp.next.x - fp.prev.x;
            let dy = fp.next.y - fp.prev.y;
            assert!(
                (dx - 5.0).abs() < 0.75 && (dy - (-3.0)).abs() < 0.75,
                "expected shift ~(5.0, -3.0), got ({dx:.2}, {dy:.2})"
            );
        }
    }

    #[test]
    fn pyramid_api_matches_convenience_api_and_fb_check_rejects_bad_tracks() {
        let prev = draw_textured_square(128, 128, 60, 60);
        let next = draw_textured_square(128, 128, 64, 62);
        // One textured point, one point on the flat background (untrackable / unstable).
        let pts = [Point2f::new(58.0, 61.0), Point2f::new(8.0, 120.0)];
        let params = LkParams {
            win_radius: 9,
            fb_max_error: Some(0.5),
            ..LkParams::default()
        };

        let a = calc_optical_flow_pyr_lk(prev.as_view(), next.as_view(), &pts, params).unwrap();
        let pp = build_gaussian_pyramid(prev.as_view(), 3).unwrap();
        let np = build_gaussian_pyramid(next.as_view(), 3).unwrap();
        let b = calc_optical_flow_pyr_lk_from_pyramids(&pp, &np, &pts, params).unwrap();
        assert_eq!(a, b);

        assert!(a[0].status, "textured point must survive the FB check");
        assert!((a[0].next.x - 62.0).abs() < 0.5 && (a[0].next.y - 63.0).abs() < 0.5);
        assert!(!a[1].status, "flat-background point must be rejected");

        // A zero-tolerance FB check rejects even the good track: proves the check is applied.
        let strict = LkParams {
            fb_max_error: Some(0.0),
            ..params
        };
        let c = calc_optical_flow_pyr_lk_from_pyramids(&pp, &np, &pts[..1], strict).unwrap();
        assert!(!c[0].status);
    }

    #[test]
    fn lk_on_strided_roi_matches_packed_copy() {
        let prev = draw_textured_square(128, 128, 60, 60);
        let next = draw_textured_square(128, 128, 63, 58);
        let roi = Rect::new(20, 20, 90, 90);
        let (pv, nv) = (
            prev.as_view().subview(roi).unwrap(),
            next.as_view().subview(roi).unwrap(),
        );
        let pts = [Point2f::new(40.0, 40.0)];
        let a = calc_optical_flow_pyr_lk(pv, nv, &pts, LkParams::default()).unwrap();
        let b = calc_optical_flow_pyr_lk(
            pv.to_owned_image().as_view(),
            nv.to_owned_image().as_view(),
            &pts,
            LkParams::default(),
        )
        .unwrap();
        assert_eq!(a, b);
        assert!(a[0].status);
    }

    #[test]
    fn point_near_border_still_tracks_when_coarse_levels_fail() {
        // At level 2 (32x32) a 7px-radius window does not fit around x=14; level 0 must still track.
        let prev = draw_textured_square(128, 128, 20, 64);
        let next = draw_textured_square(128, 128, 22, 64);
        let flow = calc_optical_flow_pyr_lk(
            prev.as_view(),
            next.as_view(),
            &[Point2f::new(14.0, 64.0)],
            LkParams::default(),
        )
        .unwrap();
        assert!(flow[0].status);
        assert!(
            (flow[0].next.x - 16.0).abs() < 0.5,
            "got {:?}",
            flow[0].next
        );
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn hungarian_matches_brute_force() {
        fn best(cost: &[f64], rows: usize, cols: usize) -> f64 {
            // Exhaustive over injective maps of the smaller side.
            fn go(c: &[f64], r: usize, rows: usize, cols: usize, used: &mut [bool]) -> f64 {
                if r == rows {
                    return 0.0;
                }
                let mut b = f64::INFINITY;
                for j in 0..cols {
                    if !used[j] {
                        used[j] = true;
                        b = b.min(c[r * cols + j] + go(c, r + 1, rows, cols, used));
                        used[j] = false;
                    }
                }
                b
            }
            if rows <= cols {
                go(cost, 0, rows, cols, &mut vec![false; cols])
            } else {
                let t: Vec<f64> = (0..cols)
                    .flat_map(|c| (0..rows).map(move |r| cost[r * cols + c]))
                    .collect();
                go(&t, 0, cols, rows, &mut vec![false; rows])
            }
        }
        let mut seed = 0x1234_5678_u64;
        for rows in 1..=5 {
            for cols in 1..=5 {
                for _ in 0..20 {
                    let cost: Vec<f64> = (0..rows * cols)
                        .map(|_| (xorshift(&mut seed) % 100) as f64 / 10.0)
                        .collect();
                    let a = tracker::assign(&cost, rows, cols);
                    assert_eq!(a.iter().flatten().count(), rows.min(cols));
                    let mut seen = vec![false; cols];
                    let mut total = 0.0;
                    for (r, c) in a.iter().enumerate() {
                        if let Some(c) = *c {
                            assert!(!seen[c], "column assigned twice");
                            seen[c] = true;
                            total += cost[r * cols + c];
                        }
                    }
                    let opt = best(&cost, rows, cols);
                    assert!(
                        (total - opt).abs() < 1e-9,
                        "{rows}x{cols}: {total} vs {opt}"
                    );
                }
            }
        }
    }

    #[test]
    fn tracker_keeps_ids_through_occlusion_and_ignores_blips() {
        let mut tr = MultiObjectTracker::new(SortParams::default()).unwrap();
        let mut seen = std::collections::HashMap::<u64, Vec<u32>>::new();
        for t in 0..40_u32 {
            let tf = t as f32;
            let mut dets = vec![
                BBox::new(10.0 + 4.0 * tf, 20.0, 24.0, 24.0), // A: right
                BBox::new(200.0 - 3.0 * tf, 120.0, 30.0, 20.0), // B: left
            ];
            if (15..18).contains(&t) {
                dets.remove(0); // A occluded for 3 frames
            }
            if t == 25 {
                dets.push(BBox::new(300.0, 300.0, 10.0, 10.0)); // one-frame false positive
            }
            for track in tr.update(&dets) {
                seen.entry(track.id).or_default().push(t);
                let d = dets[track.detection.unwrap()];
                assert!(
                    track.bbox.iou(d) > 0.7,
                    "estimate drifted from its detection"
                );
            }
        }
        let ids: Vec<u64> = {
            let mut v: Vec<u64> = seen.keys().copied().collect();
            v.sort_unstable();
            v
        };
        assert_eq!(
            ids,
            vec![1, 2],
            "the blip must never be reported, A must keep its id"
        );
        assert_eq!(seen[&1].len(), 37, "A reported in every visible frame");
        assert_eq!(seen[&2].len(), 40);
        let a = tr.tracks().iter().find(|t| t.id == 1).unwrap();
        assert!(
            (a.velocity.x - 4.0).abs() < 0.3 && a.velocity.y.abs() < 0.3,
            "{:?}",
            a.velocity
        );
    }

    #[test]
    fn tracker_drops_tracks_after_max_age_and_handles_empty_input() {
        let mut tr = MultiObjectTracker::new(SortParams {
            max_age: 2,
            ..SortParams::default()
        })
        .unwrap();
        assert!(tr.update(&[]).is_empty());
        for _ in 0..3 {
            tr.update(&[BBox::new(0.0, 0.0, 10.0, 10.0)]);
        }
        assert_eq!(tr.tracks().len(), 1);
        for _ in 0..3 {
            assert!(tr.update(&[BBox::new(0.0, 0.0, f32::NAN, 1.0)]).is_empty());
        }
        assert!(tr.tracks().is_empty());
        assert!(
            MultiObjectTracker::new(SortParams {
                iou_threshold: 1.5,
                ..SortParams::default()
            })
            .is_err()
        );
    }

    #[test]
    fn background_subtraction_feeds_tracker() {
        use purevision_imgproc::{MorphOp, find_contours, morphology_into};

        let (w, h) = (160, 120);
        let mut bg = BackgroundSubtractor::new(BackgroundParams::default()).unwrap();
        let mut tr = MultiObjectTracker::new(SortParams::default()).unwrap();
        let (mut mask, mut clean) = (
            Image::<Gray8>::new(w, h).unwrap(),
            Image::<Gray8>::new(w, h).unwrap(),
        );
        let mut seed = 99_u64;
        let mut ids = std::collections::HashSet::new();
        for t in 0..60_usize {
            // Textured static background + sensor noise; two bright squares enter at t = 5.
            let mut img = Image::<Gray8>::new(w, h).unwrap();
            let truth = [(10 + 2 * t, 20), (140 - 2 * t, 80)];
            for y in 0..h {
                for x in 0..w {
                    let mut v =
                        60 + ((x / 8 + y / 8) % 2) as i32 * 40 + (xorshift(&mut seed) % 7) as i32
                            - 3;
                    if t >= 5
                        && truth.iter().any(|&(ox, oy)| {
                            (ox..ox + 14).contains(&x) && (oy..oy + 14).contains(&y)
                        })
                    {
                        v = 230;
                    }
                    img.row_mut(y)[x] = v as u8;
                }
            }
            bg.apply(img.as_view(), &mut mask).unwrap();
            morphology_into(mask.as_view(), &mut clean, MorphOp::Open, 1).unwrap();
            let dets: Vec<BBox> = find_contours(clean.as_view())
                .unwrap()
                .into_iter()
                .filter(|c| c.bounding_box.area() >= 50)
                .map(|c| BBox::from(c.bounding_box))
                .collect();
            if t >= 5 {
                assert_eq!(dets.len(), 2, "frame {t}: {dets:?}");
            }
            for track in tr.update(&dets) {
                ids.insert(track.id);
                if t > 12 {
                    let c = track.bbox.center();
                    let err = truth
                        .iter()
                        .map(|&(ox, oy)| c.distance(Point2f::new(ox as f32 + 7.0, oy as f32 + 7.0)))
                        .fold(f32::INFINITY, f32::min);
                    assert!(err < 2.0, "frame {t}: center error {err}");
                }
            }
        }
        assert_eq!(ids.len(), 2, "{ids:?}");
        assert!(bg.background().is_some());
    }

    #[test]
    fn nms_class_aware_soft_nms_and_giou() {
        let a = BBox::from_xyxy(10.0, 10.0, 50.0, 50.0);
        let b = BBox::from_xyxy(100.0, 100.0, 140.0, 140.0);
        assert_eq!(a.to_xyxy(), [10.0, 10.0, 50.0, 50.0]);
        assert!((a.giou(a) - 1.0).abs() < 1e-6);
        assert!(a.giou(b) < 0.0, "disjoint boxes have negative GIoU");

        let dets = [
            Detection::new(BBox::new(10.0, 10.0, 40.0, 40.0), 0.92, 0),
            Detection::new(BBox::new(12.0, 12.0, 40.0, 40.0), 0.80, 0), // dup class 0
            Detection::new(BBox::new(12.0, 12.0, 40.0, 40.0), 0.85, 1), // same spot, class 1
            Detection::new(BBox::new(f32::NAN, 0.0, 10.0, 10.0), 0.99, 0), // invalid
        ];
        assert_eq!(nms(&dets, 0.5, 0.2).unwrap(), vec![0]);
        assert_eq!(class_aware_nms(&dets, 0.5, 0.2).unwrap(), vec![0, 2]);

        let soft = soft_nms(&dets, SoftNmsMethod::Gaussian { sigma: 0.5 }, 0.1).unwrap();
        assert_eq!(soft[0].0, 0);
        assert!(soft.iter().any(|&(idx, sc)| idx == 1 && sc < 0.80));
    }

    #[test]
    fn bytetrack_recovers_occluded_low_score_detections_and_respects_classes() {
        let mut bt = ByteTracker::new(ByteTrackParams::default()).unwrap();
        let mut seen = std::collections::HashMap::<u64, Vec<u32>>::new();
        for t in 0..25_u32 {
            let tf = t as f32;
            // Object A (class 0) dips to score 0.2 during frames 10..=14 (below high thresh 0.5, above low 0.1).
            let score_a = if (10..=14).contains(&t) { 0.2 } else { 0.85 };
            let mut dets = vec![
                Detection::new(BBox::new(10.0 + 3.0 * tf, 20.0, 32.0, 32.0), score_a, 0),
                Detection::new(BBox::new(200.0 - 2.0 * tf, 80.0, 36.0, 28.0), 0.90, 1),
            ];
            // Random low-confidence background noise should NEVER spawn a new track.
            if t == 12 {
                dets.push(Detection::new(BBox::new(350.0, 350.0, 20.0, 20.0), 0.25, 0));
            }
            for tr in bt.update(&dets) {
                seen.entry(tr.id).or_default().push(t);
            }
        }
        assert_eq!(seen.len(), 2, "only 2 real tracks should exist: {seen:?}");
        // Track 1 must have stayed continuously tracked across every single frame (0..25), including the low-score dip!
        assert_eq!(seen[&1].len(), 25, "Track 1 lost frames: {:?}", seen[&1]);
        assert_eq!(seen[&2].len(), 25);
    }
}
