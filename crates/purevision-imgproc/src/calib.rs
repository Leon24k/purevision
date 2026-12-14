//! Pinhole camera model, Brown-Conrady lens distortion, point undistortion, and fast precomputed
//! Q11 remap tables (`RemapTable`, `remap_into`, `undistort_into`).

use purevision_core::{Image, ImageView, Pixel, Point2f, Result, Size, VisionError};

use crate::resize::Interpolation;
use crate::rows::for_each_row;
use crate::warp::{OUTSIDE, sample_bilinear, sample_nearest};

const ONE_F: f32 = 2048.0;

/// Pinhole camera intrinsic matrix parameters:
/// `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraIntrinsics {
    /// Horizontal focal length in pixels.
    pub fx: f64,
    /// Vertical focal length in pixels.
    pub fy: f64,
    /// Principal point X coordinate in pixels.
    pub cx: f64,
    /// Principal point Y coordinate in pixels.
    pub cy: f64,
}

impl CameraIntrinsics {
    /// Creates validated camera intrinsics (`fx > 0`, `fy > 0`, all finite).
    pub fn new(fx: f64, fy: f64, cx: f64, cy: f64) -> Result<Self> {
        if !(fx.is_finite() && fy.is_finite() && cx.is_finite() && cy.is_finite())
            || fx <= 0.0
            || fy <= 0.0
        {
            return Err(VisionError::InvalidParameter {
                name: "intrinsics",
                reason: "fx and fy must be finite and > 0, and cx/cy must be finite",
            });
        }
        Ok(Self { fx, fy, cx, cy })
    }

    fn validate(self) -> Result<()> {
        let _ = Self::new(self.fx, self.fy, self.cx, self.cy)?;
        Ok(())
    }
}

/// 5-parameter Brown-Conrady radial (`k1, k2, k3`) and tangential (`p1, p2`) lens distortion
/// coefficients, using the same convention as `OpenCV`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Distortion {
    /// First radial distortion coefficient.
    pub k1: f64,
    /// Second radial distortion coefficient.
    pub k2: f64,
    /// First tangential distortion coefficient.
    pub p1: f64,
    /// Second tangential distortion coefficient.
    pub p2: f64,
    /// Third radial distortion coefficient.
    pub k3: f64,
}

impl Distortion {
    /// Zero distortion (ideal pinhole camera).
    pub const ZERO: Self = Self {
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
        k3: 0.0,
    };

    /// Creates a new [`Distortion`] coefficient set.
    pub const fn new(k1: f64, k2: f64, p1: f64, p2: f64, k3: f64) -> Self {
        Self { k1, k2, p1, p2, k3 }
    }

    /// Applies forward lens distortion to a normalized camera coordinate `(x, y)`.
    #[inline]
    pub fn distort_normalized(self, x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
        let two_xy = 2.0 * x * y;
        let xd = x * radial + self.p1 * two_xy + self.p2 * (r2 + 2.0 * x * x);
        let yd = y * radial + self.p1 * (r2 + 2.0 * y * y) + self.p2 * two_xy;
        (xd, yd)
    }

    fn validate(self) -> Result<()> {
        if ![self.k1, self.k2, self.p1, self.p2, self.k3]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(VisionError::InvalidParameter {
                name: "distortion",
                reason: "all distortion coefficients must be finite",
            });
        }
        Ok(())
    }
}

/// Undistorts a single pixel coordinate using iterative Brown-Conrady inversion (matching `OpenCV`).
///
/// If `new_intrinsics` is `None`, the undistorted point is projected back with `intrinsics`.
pub fn undistort_point(
    pt: Point2f,
    intrinsics: CameraIntrinsics,
    distortion: Distortion,
    new_intrinsics: Option<CameraIntrinsics>,
) -> Result<Point2f> {
    intrinsics.validate()?;
    distortion.validate()?;
    let out_k = new_intrinsics.unwrap_or(intrinsics);
    out_k.validate()?;

    Ok(undistort_point_unchecked(pt, intrinsics, distortion, out_k))
}

/// Undistorts a slice of pixel coordinates. See [`undistort_point`].
pub fn undistort_points(
    pts: &[Point2f],
    intrinsics: CameraIntrinsics,
    distortion: Distortion,
    new_intrinsics: Option<CameraIntrinsics>,
) -> Result<Vec<Point2f>> {
    intrinsics.validate()?;
    distortion.validate()?;
    let out_k = new_intrinsics.unwrap_or(intrinsics);
    out_k.validate()?;

    Ok(pts
        .iter()
        .map(|&p| undistort_point_unchecked(p, intrinsics, distortion, out_k))
        .collect())
}

fn undistort_point_unchecked(
    pt: Point2f,
    intrinsics: CameraIntrinsics,
    d: Distortion,
    out_k: CameraIntrinsics,
) -> Point2f {
    let x0 = (f64::from(pt.x) - intrinsics.cx) / intrinsics.fx;
    let y0 = (f64::from(pt.y) - intrinsics.cy) / intrinsics.fy;
    let (mut x, mut y) = (x0, y0);

    // Fixed-point inversion (same formulation as OpenCV's `undistortPointsIter`).
    for _ in 0..10 {
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let icdist = 1.0 / (1.0 + d.k1 * r2 + d.k2 * r4 + d.k3 * r6);
        if !icdist.is_finite() {
            break;
        }
        let dx = 2.0 * d.p1 * x * y + d.p2 * (r2 + 2.0 * x * x);
        let dy = d.p1 * (r2 + 2.0 * y * y) + 2.0 * d.p2 * x * y;
        let nx = (x0 - dx) * icdist;
        let ny = (y0 - dy) * icdist;
        let step = (nx - x).abs() + (ny - y).abs();
        x = nx;
        y = ny;
        if step < 1e-10 {
            break;
        }
    }

    Point2f::new(
        (x * out_k.fx + out_k.cx) as f32,
        (y * out_k.fy + out_k.cy) as f32,
    )
}

/// Precomputed Q11 fixed-point coordinate lookup table for zero-trigonometry per-frame [`remap_into`].
///
/// Build once (e.g. via [`RemapTable::undistort`]) and reuse on every incoming camera frame.
#[derive(Debug, Clone)]
pub struct RemapTable {
    width: usize,
    height: usize,
    src_size: Size,
    xs: Vec<u32>,
    ys: Vec<u32>,
}

impl RemapTable {
    /// Builds a remap table of size `width` x `height` sampling from images of `src_size`.
    ///
    /// `map(dx, dy)` returns `Some((sx, sy))` in source pixel coordinates, or `None` for out-of-bounds.
    pub fn from_fn<F>(width: usize, height: usize, src_size: Size, map: F) -> Result<Self>
    where
        F: Fn(usize, usize) -> Option<(f32, f32)>,
    {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        if src_size.is_empty() {
            return Err(VisionError::InvalidDimensions {
                width: src_size.width,
                height: src_size.height,
            });
        }
        let n = width
            .checked_mul(height)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        let mut xs = vec![OUTSIDE; n];
        let mut ys = vec![0_u32; n];
        let (sw, sh) = (src_size.width as f32, src_size.height as f32);

        for y in 0..height {
            let row_off = y * width;
            for x in 0..width {
                if let Some((sx, sy)) = map(x, y)
                    && sx.is_finite()
                    && sy.is_finite()
                    && sx > -0.5
                    && sy > -0.5
                    && sx < sw - 0.5
                    && sy < sh - 0.5
                {
                    xs[row_off + x] = (sx.max(0.0) * ONE_F + 0.5) as u32;
                    ys[row_off + x] = (sy.max(0.0) * ONE_F + 0.5) as u32;
                }
            }
        }

        Ok(Self {
            width,
            height,
            src_size,
            xs,
            ys,
        })
    }

    /// Precomputes a lens undistortion remap table for images of `size`.
    ///
    /// Matches `cv2.initUndistortRectifyMap` + `cv2.remap`: pass `new_intrinsics = None` to keep
    /// the original camera matrix.
    ///
    /// ```
    /// use purevision_core::{Gray8, Image, Size};
    /// use purevision_imgproc::{
    ///     CameraIntrinsics, Distortion, Interpolation, RemapTable, remap_into,
    /// };
    ///
    /// let k = CameraIntrinsics::new(500.0, 500.0, 160.0, 120.0)?;
    /// let d = Distortion::new(-0.2, 0.05, 0.0, 0.0, 0.0);
    /// let map = RemapTable::undistort(Size::new(320, 240), k, d, None)?;
    ///
    /// let src = Image::<Gray8>::new(320, 240)?;
    /// let mut dst = Image::<Gray8>::new(1, 1)?;
    /// remap_into(src.as_view(), &mut dst, &map, Interpolation::Bilinear)?;
    /// assert_eq!(dst.size(), Size::new(320, 240));
    /// # Ok::<(), purevision_core::VisionError>(())
    /// ```
    pub fn undistort(
        size: Size,
        intrinsics: CameraIntrinsics,
        distortion: Distortion,
        new_intrinsics: Option<CameraIntrinsics>,
    ) -> Result<Self> {
        intrinsics.validate()?;
        distortion.validate()?;
        let out_k = new_intrinsics.unwrap_or(intrinsics);
        out_k.validate()?;

        let (inv_fx, inv_fy) = (1.0 / out_k.fx, 1.0 / out_k.fy);
        Self::from_fn(size.width, size.height, size, |u, v| {
            let nx = (u as f64 - out_k.cx) * inv_fx;
            let ny = (v as f64 - out_k.cy) * inv_fy;
            let (xd, yd) = distortion.distort_normalized(nx, ny);
            let sx = xd * intrinsics.fx + intrinsics.cx;
            let sy = yd * intrinsics.fy + intrinsics.cy;
            Some((sx as f32, sy as f32))
        })
    }

    /// Output dimensions produced by this remap table.
    #[inline]
    pub const fn size(&self) -> Size {
        Size::new(self.width, self.height)
    }

    /// Expected source dimensions for this remap table.
    #[inline]
    pub const fn src_size(&self) -> Size {
        self.src_size
    }
}

/// Applies a precomputed [`RemapTable`] to `src`, writing into `dst` (resized automatically).
///
/// Pixels whose mapped source coordinates fall outside `src` are written as `0`.
pub fn remap_into<P>(
    src: ImageView<'_, P>,
    dst: &mut Image<P>,
    table: &RemapTable,
    interpolation: Interpolation,
) -> Result<()>
where
    P: Pixel<Subpixel = u8>,
{
    if src.size() != table.src_size {
        return Err(VisionError::DimensionMismatch {
            expected_w: table.src_size.width,
            expected_h: table.src_size.height,
            actual_w: src.width(),
            actual_h: src.height(),
        });
    }
    let (w, h) = (table.width, table.height);
    dst.resize_or_alloc(w, h)?;
    let ch = P::CHANNELS;
    let stride = dst.stride();

    for_each_row(
        dst.as_raw_slice_mut(),
        stride,
        h,
        || (),
        |(), y, drow| {
            let off = y * w;
            let xs = &table.xs[off..off + w];
            let ys = &table.ys[off..off + w];
            let out = &mut drow[..w * ch];
            match interpolation {
                Interpolation::Nearest => sample_nearest(out, src, xs, ys),
                Interpolation::Bilinear => sample_bilinear(out, src, xs, ys),
            }
        },
    );
    Ok(())
}

/// Allocates and applies a [`RemapTable`] to `src`. See [`remap_into`].
pub fn remap<P>(
    src: ImageView<'_, P>,
    table: &RemapTable,
    interpolation: Interpolation,
) -> Result<Image<P>>
where
    P: Pixel<Subpixel = u8>,
{
    let mut dst = Image::<P>::new(table.width, table.height)?;
    remap_into(src, &mut dst, table, interpolation)?;
    Ok(dst)
}

/// One-shot convenience undistortion for a single image (for video streams, precompute a
/// [`RemapTable::undistort`] and call [`remap_into`] instead).
pub fn undistort_into<P>(
    src: ImageView<'_, P>,
    dst: &mut Image<P>,
    intrinsics: CameraIntrinsics,
    distortion: Distortion,
    new_intrinsics: Option<CameraIntrinsics>,
    interpolation: Interpolation,
) -> Result<()>
where
    P: Pixel<Subpixel = u8>,
{
    let map = RemapTable::undistort(src.size(), intrinsics, distortion, new_intrinsics)?;
    remap_into(src, dst, &map, interpolation)
}

/// Allocates and undistorts `src`. See [`undistort_into`].
pub fn undistort<P>(
    src: ImageView<'_, P>,
    intrinsics: CameraIntrinsics,
    distortion: Distortion,
    new_intrinsics: Option<CameraIntrinsics>,
    interpolation: Interpolation,
) -> Result<Image<P>>
where
    P: Pixel<Subpixel = u8>,
{
    let mut dst = Image::<P>::new(src.width(), src.height())?;
    undistort_into(
        src,
        &mut dst,
        intrinsics,
        distortion,
        new_intrinsics,
        interpolation,
    )?;
    Ok(dst)
}
