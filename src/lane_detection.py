"""
lane_detection.py
-----------------
ADAS Lane Detection Module
Uses Gaussian blur → Canny edge detection → ROI masking → Hough Line Transform
to detect and overlay lane boundaries on dashcam frames.

Author: Maddisetty Bhagya Sri
"""

import cv2
import numpy as np


# ── Configuration ──────────────────────────────────────────────────────────────
CANNY_LOW       = 50
CANNY_HIGH      = 150
BLUR_KERNEL     = (5, 5)
HOUGH_THRESHOLD = 50
MIN_LINE_LEN    = 100
MAX_LINE_GAP    = 50
LANE_COLOR      = (0, 255, 100)   # Green overlay
LANE_THICKNESS  = 4


def preprocess(frame: np.ndarray) -> np.ndarray:
    """Convert to grayscale and apply Gaussian blur to reduce noise."""
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    return blur


def canny_edges(blurred: np.ndarray) -> np.ndarray:
    """Apply Canny edge detection."""
    return cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)


def region_of_interest(edges: np.ndarray) -> np.ndarray:
    """
    Mask edges to a trapezoidal ROI representing the road ahead.
    The ROI is defined as the lower 55% of the frame (road region).
    """
    h, w    = edges.shape
    mask    = np.zeros_like(edges)
    polygon = np.array([[
        (int(w * 0.05), h),
        (int(w * 0.45), int(h * 0.45)),
        (int(w * 0.55), int(h * 0.45)),
        (int(w * 0.95), h),
    ]], dtype=np.int32)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def hough_lines(roi: np.ndarray) -> np.ndarray | None:
    """Detect line segments via Probabilistic Hough Transform."""
    return cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=HOUGH_THRESHOLD,
        minLineLength=MIN_LINE_LEN,
        maxLineGap=MAX_LINE_GAP
    )


def _slope_intercept(lines: np.ndarray, h: int):
    """Separate line segments into left / right lane by slope sign."""
    left_pts, right_pts = [], []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x1 == x2:
            continue                         # skip vertical
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.4:
            continue                         # skip near-horizontal noise
        if slope < 0:
            left_pts.extend([(x1, y1), (x2, y2)])
        else:
            right_pts.extend([(x1, y1), (x2, y2)])

    def fit(pts):
        if len(pts) < 2:
            return None
        xs, ys   = zip(*pts)
        poly     = np.polyfit(xs, ys, 1)     # slope, intercept
        slope, b = poly
        y_bot    = h
        y_top    = int(h * 0.60)
        x_bot    = int((y_bot - b) / slope)
        x_top    = int((y_top - b) / slope)
        return (x_bot, y_bot, x_top, y_top)

    return fit(left_pts), fit(right_pts)


def draw_lanes(frame: np.ndarray, lines) -> np.ndarray:
    """Draw averaged left/right lane lines and a filled lane polygon."""
    overlay = np.zeros_like(frame)
    h       = frame.shape[0]

    if lines is None:
        return frame

    left, right = _slope_intercept(lines, h)

    # Draw solid lane lines
    for lane in [left, right]:
        if lane:
            x1, y1, x2, y2 = lane
            cv2.line(overlay, (x1, y1), (x2, y2), LANE_COLOR, LANE_THICKNESS)

    # Fill lane polygon if both lanes found
    if left and right:
        pts = np.array([
            [left[0],  left[1]],
            [left[2],  left[3]],
            [right[2], right[3]],
            [right[0], right[1]],
        ], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (0, 200, 80))

    return cv2.addWeighted(frame, 1.0, overlay, 0.35, 0)


def detect_lanes(frame: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Full lane detection pipeline.

    Returns
    -------
    annotated_frame : np.ndarray
    lanes_found     : bool
    """
    blurred  = preprocess(frame)
    edges    = canny_edges(blurred)
    roi      = region_of_interest(edges)
    lines    = hough_lines(roi)
    result   = draw_lanes(frame.copy(), lines)
    return result, lines is not None
