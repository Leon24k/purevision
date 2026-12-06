//! Contour extraction from binary images (outer boundary tracing + bounding box + area).

use purevision_core::{Gray8, ImageView, Point2i, Rect, Result};

/// An extracted foreground contour with ordered boundary points and summary geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Contour {
    /// Ordered boundary pixels along the outer contour.
    pub points: Vec<Point2i>,
    /// Axis-aligned bounding rectangle of the contour.
    pub bounding_box: Rect,
    /// Enclosed area: the larger of the boundary polygon area (shoelace) and the pixel count.
    pub area: f32,
}

/// Horizontal run of foreground pixels `[x0, x1)` on row `y`.
#[derive(Clone, Copy)]
struct Run {
    y: usize,
    x0: usize,
    x1: usize,
}

/// Extracts outer contours of 8-connected non-zero foreground regions from a binary image.
///
/// Contours are returned in raster order of each region's top-left pixel.
pub fn find_contours(binary: ImageView<'_, Gray8>) -> Result<Vec<Contour>> {
    let (w, h) = (binary.width(), binary.height());

    // 1. Run-length encode each row and union runs that touch the previous row's runs
    //    (8-connectivity: overlapping or diagonally adjacent). Roots are the earliest run.
    let mut runs: Vec<Run> = Vec::new();
    let mut parent: Vec<usize> = Vec::new();
    let mut prev = 0..0;
    for y in 0..h {
        let row = binary.row(y);
        let start = runs.len();
        let mut x = 0;
        while x < w {
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let x0 = x;
            while x < w && row[x] != 0 {
                x += 1;
            }
            runs.push(Run { y, x0, x1: x });
            parent.push(runs.len() - 1);
        }
        let mut j = prev.start;
        for i in start..runs.len() {
            let cur = runs[i];
            // Skip previous-row runs that end before `cur` can touch them.
            while j < prev.end && runs[j].x1 < cur.x0 {
                j += 1;
            }
            let mut k = j;
            while k < prev.end && runs[k].x0 <= cur.x1 {
                union(&mut parent, i, k);
                k += 1;
            }
        }
        prev = start..runs.len();
    }

    // 2. Aggregate bounding box and pixel count per component.
    let mut slot = vec![usize::MAX; runs.len()];
    let mut stats: Vec<(usize, Rect, usize)> = Vec::new(); // (root run, bbox, pixel count)
    for (i, &r) in runs.iter().enumerate() {
        let root = find(&mut parent, i);
        if slot[root] == usize::MAX {
            slot[root] = stats.len();
            stats.push((root, Rect::new(r.x0, r.y, 0, 0), 0));
        }
        let (_, bb, count) = &mut stats[slot[root]];
        let (right, bottom) = (bb.right().max(r.x1), bb.bottom().max(r.y + 1));
        bb.x = bb.x.min(r.x0);
        bb.y = bb.y.min(r.y);
        bb.width = right - bb.x;
        bb.height = bottom - bb.y;
        *count += r.x1 - r.x0;
    }

    // 3. Trace each outer boundary from the component's top-left pixel (start of its root run).
    Ok(stats
        .into_iter()
        .map(|(root, bounding_box, count)| {
            let points = trace_moore_boundary(binary, runs[root].x0, runs[root].y);
            let area = shoelace_area(&points).max(count as f32);
            Contour {
                points,
                bounding_box,
                area,
            }
        })
        .collect())
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    // Keep the earliest run as root so roots are the raster-first run of each component.
    let (lo, hi) = (ra.min(rb), ra.max(rb));
    parent[hi] = lo;
}

/// Moore-Neighbor contour tracing from a top-left foreground pixel `(sx, sy)`, with Jacob's
/// stopping criterion (stop when the start pixel is about to be left the same way as at first).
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
        px >= 0 && py >= 0 && px < w && py < h && binary.row(py as usize)[px as usize] != 0
    };

    let start = (sx as isize, sy as isize);
    let mut boundary = vec![Point2i::new(sx as i32, sy as i32)];
    let (mut cx, mut cy) = start;
    // Entered from West (known background since (sx, sy) is leftmost on the topmost row)
    let mut backtrack_dir: usize = 0;
    let mut first_move = None;

    let max_steps = binary.width() * binary.height() * 4;
    for _ in 0..max_steps {
        let found = (1..=8).map(|s| (backtrack_dir + s) % 8).find_map(|dir| {
            let (nx, ny) = (cx + DIRS[dir].0, cy + DIRS[dir].1);
            is_fg(nx, ny).then_some((nx, ny, dir))
        });
        let Some((nx, ny, dir)) = found else {
            break; // single isolated pixel
        };
        if (cx, cy) == start {
            match first_move {
                None => first_move = Some((nx, ny)),
                Some(m) if m == (nx, ny) => break,
                Some(_) => {}
            }
        }
        boundary.push(Point2i::new(nx as i32, ny as i32));
        cx = nx;
        cy = ny;
        // Opposite direction of the move we just took
        backtrack_dir = (dir + 4) % 8;
    }
    // The walk ends back on the start pixel; do not repeat it.
    if boundary.len() > 1 && boundary.last() == boundary.first() {
        boundary.pop();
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
