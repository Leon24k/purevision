//! Basic 2D geometry primitives used across `purevision`.

/// 2D unsigned image size (`width` x `height`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Size {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

impl Size {
    /// Creates a new `Size`.
    #[inline]
    pub const fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }

    /// Total pixel count (`width * height`), returning `None` on overflow.
    #[inline]
    pub const fn area(self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// 2D signed integer point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Point2i {
    /// X coordinate (column).
    pub x: i32,
    /// Y coordinate (row).
    pub y: i32,
}

impl Point2i {
    /// Creates a new integer point.
    #[inline]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// Converts to a floating-point [`Point2f`].
    #[inline]
    pub const fn to_f32(self) -> Point2f {
        Point2f {
            x: self.x as f32,
            y: self.y as f32,
        }
    }
}

/// 2D single-precision floating-point coordinate (used for subpixel features and optical flow).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Point2f {
    /// X coordinate (column).
    pub x: f32,
    /// Y coordinate (row).
    pub y: f32,
}

impl Point2f {
    /// Creates a new floating-point 2D point.
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Euclidean distance to `other`.
    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        self.distance_sq(other).sqrt()
    }

    /// Squared Euclidean distance to `other`.
    #[inline]
    pub fn distance_sq(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }
}

/// Axis-aligned unsigned integer rectangle (Region of Interest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Rect {
    /// Left coordinate in pixels.
    pub x: usize,
    /// Top coordinate in pixels.
    pub y: usize,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

impl Rect {
    /// Creates a new `Rect`.
    #[inline]
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Right edge (`x + width`).
    #[inline]
    pub const fn right(self) -> usize {
        self.x.saturating_add(self.width)
    }

    /// Bottom edge (`y + height`).
    #[inline]
    pub const fn bottom(self) -> usize {
        self.y.saturating_add(self.height)
    }

    /// Rectangle area in pixels.
    #[inline]
    pub const fn area(self) -> usize {
        self.width.saturating_mul(self.height)
    }

    /// Returns `true` if `width == 0` or `height == 0`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Returns `true` if `(px, py)` lies inside this rectangle.
    #[inline]
    pub const fn contains(self, px: usize, py: usize) -> bool {
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }

    /// Computes the intersection rectangle with `other`, or `None` if disjoint.
    #[inline]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = self.right().min(other.right());
        let y2 = self.bottom().min(other.bottom());
        if x2 > x1 && y2 > y1 {
            Some(Self::new(x1, y1, x2 - x1, y2 - y1))
        } else {
            None
        }
    }
}

/// 3x3 projective transform (row-major, `f64`) mapping points `p -> H * [x, y, 1]^T`.
///
/// ```
/// use purevision_core::{Homography, Point2f};
///
/// let h = Homography::from_rows([[2.0, 0.0, 5.0], [0.0, 2.0, -1.0], [0.0, 0.0, 1.0]]);
/// let p = h.apply(Point2f::new(1.0, 1.0)).unwrap();
/// assert_eq!((p.x, p.y), (7.0, 1.0));
/// let back = h.inverse().unwrap().apply(p).unwrap();
/// assert!((back.x - 1.0).abs() < 1e-6 && (back.y - 1.0).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Homography {
    /// Matrix rows.
    pub m: [[f64; 3]; 3],
}

impl Default for Homography {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Homography {
    /// The identity transform.
    pub const IDENTITY: Self = Self {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// Builds a homography from row-major rows.
    #[inline]
    pub const fn from_rows(m: [[f64; 3]; 3]) -> Self {
        Self { m }
    }

    /// Builds a homography from a 2x3 affine matrix (the last row becomes `[0, 0, 1]`).
    #[inline]
    pub const fn from_affine(m: [[f64; 3]; 2]) -> Self {
        Self {
            m: [m[0], m[1], [0.0, 0.0, 1.0]],
        }
    }

    /// Rotation by `angle` radians (positive turns x towards y, clockwise on screen) and uniform
    /// `scale` about `center`, which stays fixed.
    ///
    /// ```
    /// use purevision_core::{Homography, Point2f};
    ///
    /// let c = Point2f::new(50.0, 40.0);
    /// let quarter = Homography::rotation(c, std::f64::consts::FRAC_PI_2, 1.0);
    /// let p = quarter.apply(Point2f::new(60.0, 40.0)).unwrap();
    /// assert!((p.x - 50.0).abs() < 1e-4 && (p.y - 50.0).abs() < 1e-4);
    /// ```
    pub fn rotation(center: Point2f, angle: f64, scale: f64) -> Self {
        let (s, c) = angle.sin_cos();
        let (a, b) = (scale * c, scale * s);
        let (cx, cy) = (f64::from(center.x), f64::from(center.y));
        Self::from_affine([[a, -b, cx - a * cx + b * cy], [b, a, cy - b * cx - a * cy]])
    }

    /// Maps `p`. Returns `None` for points on the line at infinity (`w ~ 0`).
    #[inline]
    pub fn apply(&self, p: Point2f) -> Option<Point2f> {
        let (x, y) = (f64::from(p.x), f64::from(p.y));
        let m = &self.m;
        let w = m[2][0] * x + m[2][1] * y + m[2][2];
        if w.abs() < 1e-12 {
            return None;
        }
        Some(Point2f::new(
            ((m[0][0] * x + m[0][1] * y + m[0][2]) / w) as f32,
            ((m[1][0] * x + m[1][1] * y + m[1][2]) / w) as f32,
        ))
    }

    /// Matrix product `self * rhs` (apply `rhs` first, then `self`).
    #[must_use]
    pub fn compose(&self, rhs: &Self) -> Self {
        let mut out = [[0.0; 3]; 3];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (0..3).map(|k| self.m[i][k] * rhs.m[k][j]).sum();
            }
        }
        Self { m: out }
    }

    /// Inverse transform, or `None` if the matrix is singular.
    pub fn inverse(&self) -> Option<Self> {
        let m = &self.m;
        let cof = |r0: usize, r1: usize, c0: usize, c1: usize| {
            m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
        };
        let adj = [
            [cof(1, 2, 1, 2), -cof(0, 2, 1, 2), cof(0, 1, 1, 2)],
            [-cof(1, 2, 0, 2), cof(0, 2, 0, 2), -cof(0, 1, 0, 2)],
            [cof(1, 2, 0, 1), -cof(0, 2, 0, 1), cof(0, 1, 0, 1)],
        ];
        let det = m[0][0] * adj[0][0] + m[0][1] * adj[1][0] + m[0][2] * adj[2][0];
        let scale = m.iter().flatten().fold(0.0_f64, |a, v| a.max(v.abs()));
        if det.abs() <= 1e-12 * scale.powi(3).max(f64::MIN_POSITIVE) {
            return None;
        }
        Some(Self {
            m: adj.map(|row| row.map(|v| v / det)),
        })
    }

    /// Scales the matrix so that `m[2][2] == 1` (when possible), for readable comparisons.
    #[must_use]
    pub fn normalized(&self) -> Self {
        let s = self.m[2][2];
        if s.abs() < 1e-12 {
            return *self;
        }
        Self {
            m: self.m.map(|row| row.map(|v| v / s)),
        }
    }
}
