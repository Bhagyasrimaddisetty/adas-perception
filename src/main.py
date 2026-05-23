"""
main.py
-------
ADAS Perception Pipeline — Entry Point
Combines lane detection and object classification into a unified
real-time inference script. Supports webcam, video file, or image folder input.

Usage
-----
    # Run on a video file
    python src/main.py --source data/sample_frames/highway.mp4

    # Run on webcam (device 0)
    python src/main.py --source 0

    # Run on a folder of images
    python src/main.py --source data/sample_frames/ --images

    # Save output
    python src/main.py --source data/sample_frames/highway.mp4 --save

Author: Maddisetty Bhagya Sri
"""

import argparse
import time
import os
import cv2
import numpy as np

from lane_detection   import detect_lanes
from object_detection import ObjectDetector, draw_detections


# ── HUD overlay ───────────────────────────────────────────────────────────────
def draw_hud(frame: np.ndarray, fps: float, lane_ok: bool,
             warnings: list[str], frame_idx: int) -> np.ndarray:
    """Render heads-up display: FPS, lane status, warnings."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 38), (20, 20, 20), -1)
    frame = cv2.addWeighted(frame, 0.6, bar, 0.4, 0)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2, cv2.LINE_AA)

    # Lane status
    lane_text  = "LANE: OK" if lane_ok else "LANE: NOT DETECTED"
    lane_color = (0, 255, 100) if lane_ok else (0, 100, 255)
    cv2.putText(frame, lane_text, (w // 2 - 80, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, lane_color, 2, cv2.LINE_AA)

    # Frame counter
    cv2.putText(frame, f"Frame: {frame_idx}", (w - 130, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)

    # Warning banners
    for i, warn in enumerate(warnings[:3]):
        y = 70 + i * 30
        cv2.putText(frame, warn, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

    return frame


# ── Per-frame processing ───────────────────────────────────────────────────────
def process_frame(frame: np.ndarray, detector: ObjectDetector) -> tuple[np.ndarray, dict]:
    """Run full ADAS pipeline on a single frame."""
    # 1. Lane detection
    lane_frame, lane_ok = detect_lanes(frame)

    # 2. Object detection
    detections          = detector.detect(lane_frame)
    result, warnings    = draw_detections(lane_frame, detections)

    stats = {
        "lane_detected": lane_ok,
        "objects":       len(detections),
        "warnings":      warnings,
    }
    return result, stats


# ── Main loop ─────────────────────────────────────────────────────────────────
def run(source, save: bool = False, images: bool = False):
    detector   = ObjectDetector()
    out_writer = None
    frame_idx  = 0
    fps_hist   = []

    # ── Image folder mode ──
    if images:
        exts  = (".jpg", ".jpeg", ".png", ".bmp")
        files = sorted(f for f in os.listdir(source) if f.lower().endswith(exts))
        if not files:
            print(f"No images found in {source}")
            return
        for fname in files:
            frame = cv2.imread(os.path.join(source, fname))
            if frame is None:
                continue
            result, stats = process_frame(frame, detector)
            result = draw_hud(result, 0.0, stats["lane_detected"],
                              stats["warnings"], frame_idx)
            cv2.imshow("ADAS Perception", result)
            if save:
                out = os.path.join("output", f"result_{fname}")
                cv2.imwrite(out, result)
            frame_idx += 1
            if cv2.waitKey(500) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()
        return

    # ── Video / webcam mode ──
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    if save:
        os.makedirs("output", exist_ok=True)
        fourcc     = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter("output/adas_result.mp4", fourcc, fps, (w, h))

    total_warnings = 0
    t_start        = time.time()

    print("\n[ADAS] Pipeline running — press Q to quit\n")

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        result, stats = process_frame(frame, detector)
        elapsed       = time.time() - t0
        current_fps   = 1.0 / elapsed if elapsed > 0 else 0
        fps_hist.append(current_fps)

        result = draw_hud(result, current_fps, stats["lane_detected"],
                          stats["warnings"], frame_idx)

        if out_writer:
            out_writer.write(result)

        cv2.imshow("ADAS Perception", result)
        total_warnings += len(stats["warnings"])
        frame_idx      += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed_total = time.time() - t_start
    avg_fps       = np.mean(fps_hist) if fps_hist else 0

    print("\n" + "=" * 50)
    print("  ADAS SESSION SUMMARY")
    print("=" * 50)
    print(f"  Frames processed : {frame_idx}")
    print(f"  Average FPS      : {avg_fps:.1f}")
    print(f"  Total warnings   : {total_warnings}")
    print(f"  Session time     : {elapsed_total:.1f}s")
    print("=" * 50)

    cap.release()
    if out_writer:
        out_writer.release()
        print("  Output saved to  : output/adas_result.mp4")
    cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ADAS Perception Pipeline")
    parser.add_argument("--source", default="0",
                        help="Video path, image folder, or webcam index (default: 0)")
    parser.add_argument("--save",   action="store_true",
                        help="Save annotated output to output/")
    parser.add_argument("--images", action="store_true",
                        help="Process a folder of images instead of video")
    args = parser.parse_args()
    run(args.source, save=args.save, images=args.images)
