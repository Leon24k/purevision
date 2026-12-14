//! End-to-end pure-Rust ML vision glue pipeline:
//! `Frame -> letterbox + CHW f32 tensor (YOLO/ONNX ready) -> detector -> unmap -> class_aware_nms -> ByteTracker -> draw overlays`.
//!
//! Demonstrates how `purevision` bridges cameras/video with any Rust inference runtime
//! (`ort`, `burn`, `candle`, `tract`) with zero allocation churn in steady state.

use purevision::prelude::*;

fn main() -> Result<()> {
    let (w, h) = (640, 480);
    let mut source = SyntheticSource::new(w, h, 30.0)?.with_max_frames(40);
    let mut rgb = Image::<Rgb8>::new(w, h)?;
    let mut lb_scratch = Image::<Rgb8>::new(640, 640)?;
    let mut tensor = Vec::with_capacity(3 * 640 * 640);
    let mut tracker = ByteTracker::new(ByteTrackParams::default())?;
    let mut fps = FpsMeter::new(30);

    let mut seen_ids = std::collections::HashSet::new();

    while let Some(frame) = source.next_frame()? {
        let t = frame.sequence();
        frame_to_rgb_into(&frame, &mut rgb)?;

        // 1. Pre-process: letterbox 640x480 -> 640x640 + normalize to CHW f32 [0, 1]
        let lb = prepare_rgb_tensor_into(
            rgb.as_view(),
            &mut lb_scratch,
            &mut tensor,
            640,
            640,
            [114, 114, 114],
            TensorLayout::Chw,
            TensorNorm::ZERO_ONE,
        )?;
        assert_eq!(tensor.len(), 3 * 640 * 640);

        // 2. Simulated YOLO/RT-DETR model output in 640x640 letterboxed space:
        //    - Object A (class 0) moves right, dips to low confidence (0.25) during frames 15..=19
        //    - Duplicate overlapping prediction for Object A (suppressed by NMS)
        //    - Object B (class 1) moves left steadily
        let a_score = if (15..=19).contains(&t) { 0.25 } else { 0.88 };
        let ax = 60.0 + 4.0 * t as f32;
        let ay = 180.0 + lb.pad_y as f32;
        let bx = 500.0 - 3.5 * t as f32;
        let by = 300.0 + lb.pad_y as f32;

        let raw_model_boxes = [
            (ax, ay, 72.0, 72.0, a_score, 0_u32),
            (ax + 3.0, ay - 2.0, 70.0, 74.0, a_score - 0.05, 0_u32), // duplicate of A
            (bx, by, 64.0, 48.0, 0.91, 1_u32),
        ];

        // 3. Unmap model boxes back to original 640x480 image space
        let dets: Vec<Detection> = raw_model_boxes
            .iter()
            .map(|&(x, y, bw, bh, score, class_id)| {
                let (ux, uy, uw, uh) = lb.unmap_xywh(x, y, bw, bh);
                Detection::new(BBox::new(ux, uy, uw, uh), score, class_id)
            })
            .collect();

        // 4. Class-aware NMS (keeps low-score detections >= 0.1 so ByteTrack can recover them!)
        let kept = class_aware_nms(&dets, 0.45, 0.1)?;
        let filtered: Vec<Detection> = kept.into_iter().map(|i| dets[i]).collect();

        // 5. Two-stage ByteTrack association
        let tracks = tracker.update(&filtered);
        for tr in &tracks {
            seen_ids.insert(tr.id);
            let color = if tr.class_id == 0 {
                [0, 255, 128]
            } else {
                [255, 180, 0]
            };
            draw_rect(
                &mut rgb,
                Point2f::new(tr.bbox.x, tr.bbox.y),
                Point2f::new(tr.bbox.x + tr.bbox.width, tr.bbox.y + tr.bbox.height),
                &color,
                2,
            );
            let label = format!("ID{} C{} {:.2}", tr.id, tr.class_id, tr.score);
            draw_text(
                &mut rgb,
                tr.bbox.x as i64,
                (tr.bbox.y as i64 - 12).max(2),
                &label,
                &color,
                2,
            );
        }

        let current_fps = fps.tick();
        if t % 10 == 0 || t == 39 {
            println!(
                "frame {:>2} | {:>6.1} FPS | kept_nms: {} | active_tracks: {} (ids: {:?})",
                t,
                current_fps,
                filtered.len(),
                tracks.len(),
                tracks.iter().map(|tr| tr.id).collect::<Vec<_>>()
            );
        }
    }

    assert_eq!(
        seen_ids.len(),
        2,
        "expected exactly 2 persistent IDs across low-confidence occlusion, got {seen_ids:?}"
    );
    println!(
        "ML pipeline verified: {} unique IDs preserved at {:.1} FPS ({:.2} ms/frame)",
        seen_ids.len(),
        fps.fps(),
        fps.avg_frame_time().as_secs_f64() * 1000.0
    );
    Ok(())
}
