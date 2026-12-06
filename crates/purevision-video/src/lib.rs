//! Real-time video processing, sparse optical flow, and pipeline telemetry for `purevision`.

pub mod fps;
pub mod optical_flow;

pub use fps::FpsMeter;
pub use optical_flow::{
    FlowPoint, LkParams, calc_optical_flow_pyr_lk, calc_optical_flow_pyr_lk_from_pyramids,
};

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
}
