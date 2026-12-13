//! Drawing primitives for overlays: lines, rectangles, circles, markers and a small bitmap font.
//!
//! Every function clips against the image, so shapes may lie partly or fully outside it. `color`
//! is one pixel (`P::CHANNELS` values), for example `&[255, 0, 0]` on [`Rgb8`](purevision_core::Rgb8)
//! or `&[255]` on [`Gray8`](purevision_core::Gray8). `thickness` is the stroke width in pixels
//! (`0` is treated as `1`).
//!
//! ```
//! use purevision_core::{Image, Point2f, Rgb8};
//! use purevision_imgproc::draw::{draw_circle, draw_line, draw_rect, draw_text};
//!
//! let mut img = Image::<Rgb8>::new(160, 120)?;
//! draw_rect(&mut img, Point2f::new(20.0, 20.0), Point2f::new(90.0, 70.0), &[0, 255, 0], 2);
//! draw_line(&mut img, Point2f::new(0.0, 0.0), Point2f::new(159.0, 119.0), &[255, 0, 0], 1);
//! draw_circle(&mut img, Point2f::new(120.0, 40.0), 15.0, &[0, 128, 255], 1);
//! draw_text(&mut img, 22, 10, "ID 7", &[255, 255, 255], 1);
//! assert_eq!(img.as_view().pixel(20, 40), &[0, 255, 0]);
//! # Ok::<(), purevision_core::VisionError>(())
//! ```

use purevision_core::{Image, Pixel, Point2f};

/// Sets the pixel at `(x, y)` if it lies inside the image.
///
/// # Panics
///
/// If `color.len() != P::CHANNELS` (true for every function in this module).
#[inline]
pub fn draw_pixel<P>(img: &mut Image<P>, x: i64, y: i64, color: &[u8])
where
    P: Pixel<Subpixel = u8>,
{
    assert_eq!(color.len(), P::CHANNELS, "color length must equal CHANNELS");
    if x >= 0 && y >= 0 && (x as usize) < img.width() && (y as usize) < img.height() {
        let at = x as usize * P::CHANNELS;
        img.row_mut(y as usize)[at..at + P::CHANNELS].copy_from_slice(color);
    }
}

/// Fills the axis-aligned box `x0..x1` by `y0..y1` (exclusive ends), clipped to the image.
fn fill_box<P>(img: &mut Image<P>, x0: i64, y0: i64, x1: i64, y1: i64, color: &[u8])
where
    P: Pixel<Subpixel = u8>,
{
    assert_eq!(color.len(), P::CHANNELS, "color length must equal CHANNELS");
    let clip = |v: i64, max: usize| v.clamp(0, max as i64) as usize;
    let (x0, x1) = (clip(x0, img.width()), clip(x1, img.width()));
    for y in clip(y0, img.height())..clip(y1, img.height()) {
        for px in img.row_mut(y)[x0 * P::CHANNELS..x1 * P::CHANNELS].chunks_exact_mut(P::CHANNELS) {
            px.copy_from_slice(color);
        }
    }
}

/// Stamps a `thickness`-sized square centered on `(x, y)`.
fn stamp<P>(img: &mut Image<P>, x: i64, y: i64, color: &[u8], thickness: usize)
where
    P: Pixel<Subpixel = u8>,
{
    // Saturating: callers may pass coordinates rounded from huge floats.
    let t = thickness.clamp(1, i32::MAX as usize) as i64;
    let (x0, y0) = (x.saturating_sub((t - 1) / 2), y.saturating_sub((t - 1) / 2));
    fill_box(
        img,
        x0,
        y0,
        x0.saturating_add(t),
        y0.saturating_add(t),
        color,
    );
}

/// Draws the segment from `a` to `b`.
pub fn draw_line<P>(img: &mut Image<P>, a: Point2f, b: Point2f, color: &[u8], thickness: usize)
where
    P: Pixel<Subpixel = u8>,
{
    if !(a.x.is_finite() && a.y.is_finite() && b.x.is_finite() && b.y.is_finite()) {
        return;
    }
    // f64 keeps the arithmetic exact for segments that start very far away.
    let (ax, ay) = (f64::from(a.x), f64::from(a.y));
    let (dx, dy) = (f64::from(b.x) - ax, f64::from(b.y) - ay);
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0);

    // Clip the parameter range to the part within one stroke width of the image (Liang-Barsky),
    // so the walk below is bounded by the image size however long the segment is.
    let margin = thickness as f64 + 1.0;
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (start, delta, max) in [(ax, dx, img.width() as f64), (ay, dy, img.height() as f64)] {
        let (lo, hi) = (-margin, max + margin);
        if delta == 0.0 {
            if start < lo || start > hi {
                return;
            }
        } else {
            let (u, v) = ((lo - start) / delta, (hi - start) / delta);
            t0 = t0.max(u.min(v));
            t1 = t1.min(u.max(v));
        }
    }
    if t0 > t1 {
        return;
    }
    // Walk the clipped part in `n` equal steps of at most one pixel. The cap is a backstop for
    // coordinates so large that the clip itself loses precision.
    let cap = 2.0 * (img.width() + img.height()) as f64 + 4.0 * margin + 2.0;
    let n = ((t1 - t0) * steps).ceil().clamp(1.0, cap) as usize;
    for k in 0..=n {
        let t = t0 + (t1 - t0) * (k as f64 / n as f64);
        let (x, y) = (ax + dx * t, ay + dy * t);
        stamp(img, x.round() as i64, y.round() as i64, color, thickness);
    }
}

/// Draws the outline of the axis-aligned rectangle with corners `top_left` and `bottom_right`.
pub fn draw_rect<P>(
    img: &mut Image<P>,
    top_left: Point2f,
    bottom_right: Point2f,
    color: &[u8],
    thickness: usize,
) where
    P: Pixel<Subpixel = u8>,
{
    let (tl, br) = (top_left, bottom_right);
    let corners = [tl, Point2f::new(br.x, tl.y), br, Point2f::new(tl.x, br.y)];
    for i in 0..4 {
        draw_line(img, corners[i], corners[(i + 1) % 4], color, thickness);
    }
}

/// Draws a circle outline of the given `radius` around `center`.
pub fn draw_circle<P>(
    img: &mut Image<P>,
    center: Point2f,
    radius: f32,
    color: &[u8],
    thickness: usize,
) where
    P: Pixel<Subpixel = u8>,
{
    if !(center.x.is_finite() && center.y.is_finite() && radius.is_finite() && radius >= 0.0) {
        return;
    }
    // One step per pixel of circumference, capped so absurd radii cannot stall the caller.
    let steps = ((radius * std::f32::consts::TAU).ceil() as usize).clamp(8, 1 << 16);
    for i in 0..steps {
        let angle = i as f32 / steps as f32 * std::f32::consts::TAU;
        let (x, y) = (
            center.x + radius * angle.cos(),
            center.y + radius * angle.sin(),
        );
        stamp(img, x.round() as i64, y.round() as i64, color, thickness);
    }
}

/// Draws a `+` marker with arms of `size` pixels at `center` (handy for keypoints).
pub fn draw_marker<P>(
    img: &mut Image<P>,
    center: Point2f,
    size: f32,
    color: &[u8],
    thickness: usize,
) where
    P: Pixel<Subpixel = u8>,
{
    let c = center;
    draw_line(
        img,
        Point2f::new(c.x - size, c.y),
        Point2f::new(c.x + size, c.y),
        color,
        thickness,
    );
    draw_line(
        img,
        Point2f::new(c.x, c.y - size),
        Point2f::new(c.x, c.y + size),
        color,
        thickness,
    );
}

/// Glyph cell size of the built-in font, in font pixels (3x5 glyph plus one pixel of spacing).
const CELL: (i64, i64) = (4, 6);

/// 3x5 glyphs, one octal digit per row (top row first, most significant bit on the left).
fn glyph(c: char) -> u16 {
    match c.to_ascii_uppercase() {
        '0' => 0o75557,
        '1' => 0o26227,
        '2' => 0o71747,
        '3' => 0o71717,
        '4' => 0o55711,
        '5' => 0o74717,
        '6' => 0o74757,
        '7' => 0o71222,
        '8' => 0o75757,
        '9' => 0o75717,
        'A' => 0o25755,
        'B' => 0o65656,
        'C' => 0o34443,
        'D' => 0o65556,
        'E' => 0o74647,
        'F' => 0o74644,
        'G' => 0o34553,
        'H' => 0o55755,
        'I' => 0o72227,
        'J' => 0o11152,
        'K' => 0o55655,
        'L' => 0o44447,
        'M' => 0o57755,
        'N' => 0o65555,
        'O' => 0o25552,
        'P' => 0o65644,
        'Q' => 0o25563,
        'R' => 0o65655,
        'S' => 0o34216,
        'T' => 0o72222,
        'U' => 0o55557,
        'V' => 0o55552,
        'W' => 0o55775,
        'X' => 0o55255,
        'Y' => 0o55222,
        'Z' => 0o71247,
        '.' => 0o00002,
        ',' => 0o00024,
        ':' => 0o02020,
        '-' => 0o00700,
        '+' => 0o02720,
        '=' => 0o07070,
        '_' => 0o00007,
        '%' => 0o51245,
        '/' => 0o11244,
        '#' => 0o57575,
        '(' => 0o24442,
        ')' => 0o21112,
        '!' => 0o22202,
        ' ' => 0,
        _ => 0o71202, // '?'
    }
}

/// Draws `text` with its top-left corner at `(x, y)` using a built-in 3x5 bitmap font, each font
/// pixel `scale` image pixels wide. Covers digits, letters (drawn as capitals) and
/// ``. , : - + = _ % / # ( ) !``; anything else renders as `?`. Returns the drawn width in pixels.
///
/// Meant for labels such as track ids and FPS counters, not typography.
pub fn draw_text<P>(
    img: &mut Image<P>,
    x: i64,
    y: i64,
    text: &str,
    color: &[u8],
    scale: usize,
) -> usize
where
    P: Pixel<Subpixel = u8>,
{
    let s = scale.clamp(1, i32::MAX as usize) as i64;
    let mut pen = x;
    for c in text.chars() {
        let bits = glyph(c);
        for row in 0..5 {
            for col in 0..3 {
                if bits >> (14 - (row * 3 + col)) & 1 == 1 {
                    let (px, py) = (pen.saturating_add(col * s), y.saturating_add(row * s));
                    fill_box(
                        img,
                        px,
                        py,
                        px.saturating_add(s),
                        py.saturating_add(s),
                        color,
                    );
                }
            }
        }
        pen = pen.saturating_add(CELL.0 * s);
    }
    pen.saturating_sub(x).max(0) as usize
}

/// Height in pixels of one line of [`draw_text`] at `scale`, including line spacing.
pub fn text_line_height(scale: usize) -> usize {
    CELL.1 as usize * scale.max(1)
}
