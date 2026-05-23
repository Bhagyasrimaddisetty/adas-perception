"""
object_detection.py
-------------------
ADAS Object Detection Module
Uses a pre-trained YOLOv5s model (PyTorch Hub) to detect and classify
vehicles, pedestrians, and cyclists in dashcam frames.

Author: Maddisetty Bhagya Sri
"""

import cv2
import numpy as np
import torch

# ── Target classes from COCO dataset relevant to ADAS ─────────────────────────
ADAS_CLASSES = {
    0:  ("person",     (0, 165, 255)),   # Orange
    1:  ("bicycle",    (255, 191, 0)),   # Cyan-yellow
    2:  ("car",        (0, 0, 255)),     # Red
    3:  ("motorcycle", (255, 0, 255)),   # Magenta
    5:  ("bus",        (128, 0, 128)),   # Purple
    7:  ("truck",      (0, 69, 255)),    # Deep orange
    9:  ("traffic light", (0, 255, 255)), # Yellow
    11: ("stop sign",  (0, 0, 200)),     # Dark red
}

CONFIDENCE_THRESHOLD = 0.45
IOU_THRESHOLD        = 0.45
IMG_SIZE             = 640


class ObjectDetector:
    """
    Wraps YOLOv5s loaded from PyTorch Hub for ADAS object detection.
    Falls back to a lightweight mock detector if torch.hub is unavailable
    (e.g. no internet / offline environment).
    """

    def __init__(self, confidence: float = CONFIDENCE_THRESHOLD):
        self.confidence = confidence
        self.model      = None
        self._load_model()

    def _load_model(self):
        try:
            self.model = torch.hub.load(
                "ultralytics/yolov5", "yolov5s",
                pretrained=True, verbose=False
            )
            self.model.conf = self.confidence
            self.model.iou  = IOU_THRESHOLD
            self.model.classes = list(ADAS_CLASSES.keys())
            print("[ObjectDetector] YOLOv5s loaded successfully.")
        except Exception as e:
            print(f"[ObjectDetector] Could not load YOLOv5 from hub: {e}")
            print("[ObjectDetector] Running in MOCK mode — no detections.")
            self.model = None

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single BGR frame.

        Returns
        -------
        detections : list of dicts with keys:
            label, confidence, bbox (x1, y1, x2, y2), color
        """
        if self.model is None:
            return []

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, size=IMG_SIZE)
        df      = results.pandas().xyxy[0]

        detections = []
        for _, row in df.iterrows():
            cls_id = int(row["class"])
            if cls_id not in ADAS_CLASSES:
                continue
            label, color = ADAS_CLASSES[cls_id]
            detections.append({
                "label":      label,
                "confidence": float(row["confidence"]),
                "bbox":       (int(row["xmin"]), int(row["ymin"]),
                               int(row["xmax"]), int(row["ymax"])),
                "color":      color,
            })
        return detections


def draw_detections(frame: np.ndarray, detections: list[dict]) -> tuple[np.ndarray, list[str]]:
    """
    Draw bounding boxes and labels on frame.

    Returns
    -------
    annotated_frame : np.ndarray
    warnings        : list of warning strings (lane intrusion events)
    """
    warnings = []
    h, w     = frame.shape[:2]
    lane_x1  = int(w * 0.30)    # approximate left lane boundary
    lane_x2  = int(w * 0.70)    # approximate right lane boundary

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color           = det["color"]
        label           = det["label"]
        conf            = det["confidence"]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        text      = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Lane intrusion check: object centre inside lane boundaries
        cx = (x1 + x2) // 2
        if lane_x1 < cx < lane_x2 and label in ("person", "car", "truck", "motorcycle"):
            warnings.append(f"⚠ LANE INTRUSION: {label} detected in lane")
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

    return frame, warnings
