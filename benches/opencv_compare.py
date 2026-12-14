"""Times OpenCV on the same inputs and operators as `examples/bench_compare.rs`.

Usage:
    cargo run --release -p purevision --example bench_compare -- <dir>
    python benches/opencv_compare.py <dir>     # needs opencv-python (cv2) and numpy

Prints a Markdown table comparing the median times (ms) with `<dir>/purevision.csv`.
"""

import csv
import statistics
import sys
import time

import cv2
import numpy as np

RUNS = 60


def median_ms(f):
    for _ in range(5):
        f()
    times = []
    for _ in range(RUNS):
        s = time.perf_counter()
        f()
        times.append((time.perf_counter() - s) * 1e3)
    return statistics.median(times)


def main(d):
    rgb1 = cv2.cvtColor(cv2.imread(f"{d}/bench_input.png"), cv2.COLOR_BGR2RGB)
    rgb2 = cv2.cvtColor(cv2.imread(f"{d}/bench_input2.png"), cv2.COLOR_BGR2RGB)
    g1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(g1, (0, 0), 1.4)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    tilt = np.array([[0.95, 0.1, 10.0], [-0.08, 0.97, 5.0], [1e-4, 5e-5, 1.0]])
    fast = cv2.FastFeatureDetector_create(20, True)
    orb = cv2.ORB_create(500)
    _, d1 = orb.detectAndCompute(g1, None)
    _, d2 = orb.detectAndCompute(g2, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    src = np.array([[(i * 37) % 640, (i * 53) % 480] for i in range(200)], np.float32)
    dst = cv2.perspectiveTransform(src[None], tilt)[0]
    dst[::3, 0] += 50.0
    lk_pts = cv2.goodFeaturesToTrack(g1, 40, 0.01, 10)
    mog = cv2.createBackgroundSubtractorMOG2()
    mog.apply(g1)
    pv_edges = cv2.imread(f"{d}/pv_canny.png", cv2.IMREAD_GRAYSCALE)  # same edge map as the Rust side
    # Preallocated outputs, like the `*_into` calls on the Rust side.
    out = np.empty((480, 640), np.uint8)
    half = np.empty((240, 320), np.uint8)
    aff_m = np.array([[0.95, 0.1, 10.0], [-0.08, 0.97, 5.0]], np.float64)
    cam_k = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], np.float64)
    cam_d = np.array([-0.2, 0.05, 0.001, -0.001, 0.0], np.float64)
    map1, map2 = cv2.initUndistortRectifyMap(cam_k, cam_d, None, cam_k, (640, 480), cv2.CV_16SC2)
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    mean = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
    inv_std = (1.0 / np.array([0.229, 0.224, 0.225], np.float32))[:, None, None]

    ops = {
        "rgb_to_gray": lambda: cv2.cvtColor(rgb1, cv2.COLOR_RGB2GRAY, dst=out),
        "gaussian_blur_s1.4": lambda: cv2.GaussianBlur(g1, (0, 0), 1.4),
        "sobel_xy_f32": lambda: (cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1)),
        "canny_50_150": lambda: cv2.Canny(blurred, 50, 150, L2gradient=True),
        "otsu_threshold": lambda: cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU),
        "morph_open_5x5": lambda: cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel),
        "resize_bilinear_320x240": lambda: cv2.resize(g1, (320, 240), dst=half, interpolation=cv2.INTER_LINEAR),
        "pyr_down": lambda: cv2.pyrDown(g1, dst=half),
        "warp_perspective_bilinear": lambda: cv2.warpPerspective(g1, tilt, (640, 480), flags=cv2.INTER_LINEAR),
        "warp_affine_bilinear": lambda: cv2.warpAffine(g1, aff_m, (640, 480), flags=cv2.INTER_LINEAR),
        "remap_undistort": lambda: cv2.remap(g1, map1, map2, cv2.INTER_LINEAR, dst=out),
        "clahe_8x8": lambda: clahe_op.apply(g1, dst=out),
        "rgb_to_chw_tensor": lambda: (np.transpose(rgb1, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0) - mean) * inv_std,
        "hough_lines_t80": lambda: cv2.HoughLines(pv_edges, 1, np.pi / 180, 80),
        "find_contours_external": lambda: cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE),
        "fast9_t20_nms": lambda: fast.detect(g1),
        "good_features_40": lambda: cv2.goodFeaturesToTrack(g1, 40, 0.01, 10),
        "orb_500": lambda: orb.detectAndCompute(g1, None),
        "match_hamming_crosscheck": lambda: bf.match(d1, d2),
        "find_homography_ransac_200": lambda: cv2.findHomography(src, dst, cv2.RANSAC, 3.0),
        "lk_40pts_3levels": lambda: cv2.calcOpticalFlowPyrLK(g1, g2, lk_pts, None, winSize=(15, 15), maxLevel=2),
        "background_subtraction": lambda: mog.apply(g2),
    }

    # Accuracy on identical inputs.
    pv_blur = cv2.imread(f"{d}/pv_blur.png", cv2.IMREAD_GRAYSCALE)
    pv_canny = cv2.imread(f"{d}/pv_canny.png", cv2.IMREAD_GRAYSCALE)
    cv_blur = cv2.GaussianBlur(g1, (11, 11), 1.4, borderType=cv2.BORDER_REPLICATE)
    blur_diff = np.abs(pv_blur.astype(int) - cv_blur.astype(int))
    cv_canny = cv2.Canny(pv_blur, 50, 150, L2gradient=True)
    agree = (pv_canny > 0) == (cv_canny > 0)
    print(f"Gaussian blur vs OpenCV (11x11, replicate): mean |diff| {blur_diff.mean():.3f}, max {blur_diff.max()}")
    print(f"Canny vs OpenCV on identical input: {agree.mean() * 100:.2f}% pixels agree, "
          f"edge pixels {int((pv_canny > 0).sum())} vs {int((cv_canny > 0).sum())}")
    pv_undist = cv2.imread(f"{d}/pv_undistort.png", cv2.IMREAD_GRAYSCALE)
    if pv_undist is not None:
        cv_undist = cv2.remap(g1, map1, map2, cv2.INTER_LINEAR)
        udiff = np.abs(pv_undist.astype(int) - cv_undist.astype(int))
        print(f"Undistort remap vs OpenCV: mean |diff| {udiff.mean():.3f}, max {udiff.max()}")
    pv_clahe = cv2.imread(f"{d}/pv_clahe.png", cv2.IMREAD_GRAYSCALE)
    if pv_clahe is not None:
        cv_clahe = clahe_op.apply(g1)
        cdiff = np.abs(pv_clahe.astype(int) - cv_clahe.astype(int))
        print(f"CLAHE 8x8 vs OpenCV: mean |diff| {cdiff.mean():.3f}, p95 {np.percentile(cdiff, 95):.1f}")
    print()

    with open(f"{d}/purevision.csv") as f:
        ours = {r["op"]: float(r["ms"]) for r in csv.DictReader(f)}

    print(f"OpenCV {cv2.__version__}, {cv2.getNumThreads()} threads\n")
    print("| Operator (640x480) | purevision | OpenCV | ratio |")
    print("|---|---:|---:|---:|")
    for name, f in ops.items():
        cv_ms = median_ms(f)
        pv = ours.get(name)
        ratio = f"{pv / cv_ms:.1f}x" if pv else "-"
        pv_s = f"{pv:.3f}" if pv else "-"
        print(f"| {name} | {pv_s} | {cv_ms:.3f} | {ratio} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
