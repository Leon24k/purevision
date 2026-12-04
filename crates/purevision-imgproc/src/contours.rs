//! Contour extraction from binary images (outer boundary tracing + bounding box + area).

use std::collections::VecDeque;

use purevision_core::{Gray8, ImageView, Point2i, Rect, Result};

/// An extracted foreground contour with ordered boundary points and summary geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Contour {
    /// Ordered boundary pixels along the outer contour.
    pub points: Vec<Point2i>,
    /// Axis-aligned bounding rectangle of the contour.
    pub bounding_box: Rect,
    /// Absolute enclosed polygon area (via the shoelace formula).
    pub area: f32,
}

/// Extracts outer contours of 8-connected non-zero foreground regions from a binary image.
pub fn find_contours(binary: ImageView<'_, Gray8>) -> Result<Vec<Contour>> {
    let w = binary.width();
    let h = binary.height();
    let mut visited = vec![false; w * h];
    let mut contours = Vec::new();

    for y in 0..h {
        let row = binary.row(y);
        for x in 0..w {
            if row[x] == 0 || visited[y * w + x] {
                continue;
            }

            // Collect the 8-connected component via BFS and mark visited
            let mut min_x = x;
            let mut max_x = x;
            let mut min_y = y;
            let mut max_y = y;
            let mut component = Vec::new();
            let mut queue = VecDeque::new();
            visited[y * w + x] = true;
            queue.push_back((x, y));

            while let Some((cx, cy)) = queue.pop_front() {
                component.push((cx, cy));
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let y0 = cy.saturating_sub(1);
                let y1 = (cy + 1).min(h - 1);
                let x0 = cx.saturating_sub(1);
                let x1 = (cx + 1).min(w - 1);

                for ny in y0..=y1 {
                    let nrow = binary.row(ny);
                    for (nx, &px) in nrow.iter().enumerate().take(x1 + 1).skip(x0) {
                        let idx = ny * w + nx;
                        if px != 0 && !visited[idx] {
                            visited[idx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            // Trace outer boundary starting from top-left pixel (x, y) using Moore-Neighbor tracing
            let points = trace_moore_boundary(binary, x, y);
            let area = shoelace_area(&points).max(component.len() as f32);
            let bounding_box = Rect::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1);

            contours.push(Contour {
                points,
                bounding_box,
                area,
            });
        }
    }

    Ok(contours)
}

/// Moore-Neighbor contour tracing starting from a guaranteed top-left foreground pixel `(sx, sy)`.
fn trace_moore_boundary(binary: ImageView<'_, Gray8>, sx: usize, sy: usize) -> Vec<Point2i> {
    // Clockwise 8-neighborhood offsets starting from West (-1, 0)
    const DIRS: [(isize, isize); 8] = [
        (-1, 0),  // 0: W
        (-1, -1), // 1: NW
        (0, -1),  // 2: N
        (1, -1),  // 3: NE
        (1, 0),   // 4: E
        (1, 1),   // 5: SE
        (0, 1),   // 6: S
        (-1, 1),  // 7: SW
    ];

    let w = binary.width() as isize;
    let h = binary.height() as isize;
    let is_fg = |px: isize, py: isize| -> bool {
        if px < 0 || py < 0 || px >= w || py >= h {
            return false;
        }
        binary.row(py as usize)[px as usize] != 0
    };

    let mut boundary = vec![Point2i::new(sx as i32, sy as i32)];
    let mut cx = sx as isize;
    let mut cy = sy as isize;
    // Entered from West (known background since (sx, sy) is leftmost on the topmost row)
    let mut backtrack_dir: usize = 0;

    let max_steps = binary.width() * binary.height() * 4;
    for _ in 0..max_steps {
        let mut found = None;
        for step in 1..=8 {
            let dir = (backtrack_dir + step) % 8;
            let nx = cx + DIRS[dir].0;
            let ny = cy + DIRS[dir].1;
            if is_fg(nx, ny) {
                found = Some((nx, ny, dir));
                break;
            }
        }

        let Some((nx, ny, dir)) = found else {
            // Single isolated pixel
            break;
        };

        if nx == sx as isize && ny == sy as isize && boundary.len() > 1 {
            break;
        }

        boundary.push(Point2i::new(nx as i32, ny as i32));
        cx = nx;
        cy = ny;
        // Opposite direction of the move we just took
        backtrack_dir = (dir + 4) % 8;
    }

    boundary
}

fn shoelace_area(points: &[Point2i]) -> f32 {
    if points.len() < 3 {
        return 0.0;
    }
    let mut sum = 0_i64;
    for i in 0..points.len() {
        let p1 = points[i];
        let p2 = points[(i + 1) % points.len()];
        sum += i64::from(p1.x) * i64::from(p2.y) - i64::from(p2.x) * i64::from(p1.y);
    }
    (sum.abs() as f32) * 0.5
}
