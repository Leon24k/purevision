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
