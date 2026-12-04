//! Real-time video processing, sparse optical flow, and pipeline telemetry for `purevision`.

pub mod fps;
pub mod optical_flow;

pub use fps::FpsMeter;
pub use optical_flow::{FlowPoint, LkParams, calc_optical_flow_pyr_lk};

#[cfg(test)]
mod tests {
    use purevision_core::{Gray8, Image, Point2f};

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
}
