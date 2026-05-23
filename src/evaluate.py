"""
evaluate.py
-----------
ADAS Pipeline Evaluation Script
Measures lane detection stability and object classification accuracy
across a labelled test set.

Usage
-----
    python src/evaluate.py --frames data/sample_frames/ --labels data/labels.csv

Author: Maddisetty Bhagya Sri
"""

import os
import csv
import argparse
import cv2
import numpy as np

from lane_detection   import detect_lanes
from object_detection import ObjectDetector


# ── Lane Detection Evaluation ─────────────────────────────────────────────────
def evaluate_lanes(frames_dir: str) -> dict:
    """
    Run lane detection on every image in frames_dir.
    Reports detection rate (% of frames where lanes were found).
    """
    exts    = (".jpg", ".jpeg", ".png")
    files   = [f for f in os.listdir(frames_dir) if f.lower().endswith(exts)]
    total   = len(files)
    found   = 0
    fp_rate = 0  # false positives (manual review needed for ground truth)

    print(f"\n[Evaluation] Lane detection on {total} frames...")
    for fname in files:
        frame = cv2.imread(os.path.join(frames_dir, fname))
        if frame is None:
            continue
        _, lane_ok = detect_lanes(frame)
        if lane_ok:
            found += 1

    detection_rate = found / total * 100 if total > 0 else 0
    print(f"  Frames with lanes detected : {found}/{total} ({detection_rate:.1f}%)")
    return {"total": total, "detected": found, "rate": detection_rate}


# ── Object Detection Evaluation ───────────────────────────────────────────────
def evaluate_objects(frames_dir: str, labels_csv: str,
                     confidence_threshold: float = 0.87) -> dict:
    """
    Compare YOLOv5 detections against ground-truth labels.
    Labels CSV format: filename, class_label, x1, y1, x2, y2

    Computes:
        - Precision, Recall per class
        - Overall accuracy at given confidence threshold
    """
    detector = ObjectDetector(confidence=confidence_threshold)

    # Load ground truth
    ground_truth: dict[str, list] = {}
    if os.path.exists(labels_csv):
        with open(labels_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = row["filename"]
                ground_truth.setdefault(fname, []).append(row["class_label"])

    if not ground_truth:
        print("[Evaluation] No labels CSV found — skipping object accuracy eval.")
        return {}

    tp, fp, fn = 0, 0, 0
    class_stats: dict[str, dict] = {}

    exts  = (".jpg", ".jpeg", ".png")
    files = [f for f in os.listdir(frames_dir) if f.lower().endswith(exts)]

    print(f"\n[Evaluation] Object detection on {len(files)} labelled frames...")

    for fname in files:
        frame = cv2.imread(os.path.join(frames_dir, fname))
        if frame is None:
            continue

        detections    = detector.detect(frame)
        pred_labels   = [d["label"] for d in detections]
        true_labels   = ground_truth.get(fname, [])

        for label in true_labels:
            class_stats.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})
            if label in pred_labels:
                tp += 1
                class_stats[label]["tp"] += 1
            else:
                fn += 1
                class_stats[label]["fn"] += 1

        for label in pred_labels:
            if label not in true_labels:
                fp += 1
                class_stats.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})
                class_stats[label]["fp"] += 1

    precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)

    print(f"\n  Overall Precision : {precision:.1f}%")
    print(f"  Overall Recall    : {recall:.1f}%")
    print(f"  F1 Score          : {f1:.1f}%")
    print(f"\n  Per-class breakdown:")
    for cls, s in class_stats.items():
        p = s["tp"] / (s["tp"] + s["fp"]) * 100 if (s["tp"] + s["fp"]) > 0 else 0
        r = s["tp"] / (s["tp"] + s["fn"]) * 100 if (s["tp"] + s["fn"]) > 0 else 0
        print(f"    {cls:<15} Precision: {p:.1f}%  Recall: {r:.1f}%")

    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ADAS Evaluation")
    parser.add_argument("--frames", required=True,
                        help="Path to folder of test frames")
    parser.add_argument("--labels", default="data/labels.csv",
                        help="Path to ground-truth labels CSV")
    parser.add_argument("--conf",   type=float, default=0.87,
                        help="Confidence threshold (default: 0.87)")
    args = parser.parse_args()

    print("\n" + "=" * 50)
    print("  ADAS EVALUATION REPORT")
    print("=" * 50)
    evaluate_lanes(args.frames)
    evaluate_objects(args.frames, args.labels, args.conf)
    print("=" * 50 + "\n")
