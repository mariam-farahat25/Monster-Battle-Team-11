"""
modules/p01_object_finder.py - Object Detector & Label Smoother (Student 1)
===========================================================================
Lab 5 Style Object Detection:
- Loads `coco_labels.txt` and wraps OpenCV DNN (YOLOv5 ONNX / MobileNet-SSD)
  plus a built-in Mock Detector for zero-dependency out-of-the-box testing.
- Filters detections to `config.ALLOWED_CLASSES` (remapping confusable classes
  like `bowl` -> `cup` when appropriate).
- Applies a temporal `LabelSmoother` buffer so a brief 1-2 frame
  misclassification does not swap a player's monster mid-battle.

Data Contract:
    Input:  BGR frame (`np.ndarray`, shape HxWx3)
    Output: `List[Detection]` where each `Detection` has
            `(class_name: str, confidence: float, bbox: (x1, y1, x2, y2))`
"""

from __future__ import annotations

import math
import os
import time
from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from config import BBox, Detection
from modules.p02_object_tracker import ObjectTracker


def load_coco_labels(labels_path: str = config.COCO_LABELS_PATH) -> List[str]:
    """Load COCO class names from disk, one label per line."""
    if not os.path.exists(labels_path):
        return list(config.ALLOWED_CLASSES)
    with open(labels_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


class LabelSmoother:
    """
    Temporal majority-voting buffer for class labels.
    Prevents brief misclassifications (e.g., 'cup' -> 'bowl') from
    changing the active monster mid-battle.
    """

    def __init__(self, window_size: int = config.LABEL_SMOOTH_WINDOW) -> None:
        self.window_size = max(1, window_size)
        self._history: Dict[str, Deque[str]] = {}
        self._spatial_tracker = ObjectTracker()

    def smooth(self, slot_key: str, raw_label: str) -> str:
        """Record `raw_label` for `slot_key` and return the majority label."""
        if slot_key not in self._history:
            self._history[slot_key] = deque(maxlen=self.window_size)
        self._history[slot_key].append(raw_label)
        counts = Counter(self._history[slot_key])
        return counts.most_common(1)[0][0]

    def reset(self) -> None:
        """Clear all smoothing buffers (e.g., on battle reset)."""
        self._history.clear()
        self._spatial_tracker.reset()

    def smooth_detections(self, detections: List[Detection], width: int) -> List[Detection]:
        tracks = self._spatial_tracker.update(detections, frame_width=width)
        alive = {str(t.track_id) for t in tracks}
        self._history = {k: v for k, v in self._history.items() if k in alive}
        # Return detections in their original order, using spatially matched IDs.
        visible = [t for t in tracks if t.missed_count == 0]
        labels = {t.track_id: self.smooth(str(t.track_id), t.class_name) for t in visible}
        result = []
        for det in detections:
            match = next((t for t in visible if t.bbox == det.bbox and t.class_name == det.class_name), None)
            if match is not None:
                result.append(Detection(labels[match.track_id], det.confidence, det.bbox))
                visible.remove(match)
        return result


class ObjectFinder:
    """
    Unified object detector supporting:
      1. OpenCV DNN (YOLOv5 ONNX or MobileNet-SSD Caffe) when weights exist.
      2. Mock mode (synthetic moving objects on desk) for instant testing.
      3. Contour fallback when webcam is active without DNN weights.
    """

    def __init__(
        self,
        use_mock: bool = False,
        conf_threshold: float = config.DETECTION_CONF_THRESHOLD,
        nms_threshold: float = config.NMS_IOU_THRESHOLD,
    ) -> None:
        self.use_mock = use_mock
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.coco_labels: List[str] = load_coco_labels()
        self.smoother = LabelSmoother()

        self.backend: str = "mock" if use_mock else "none"
        self.net: Optional[cv2.dnn.Net] = None
        self._mock_start_t: float = time.perf_counter()
        self._mock_p1_class: str = "cup"
        self._mock_p2_class: str = "apple"
        self._mock_p1_extra: bool = False  # Toggleable 2nd object for evolution demo

        if not use_mock:
            self._init_dnn_backend()

    def _init_dnn_backend(self) -> None:
        """Attempt to load YOLOv5 ONNX or MobileNet-SSD if weights are present."""
        if os.path.exists(config.YOLO_ONNX_PATH):
            self.net = cv2.dnn.readNetFromONNX(np.fromfile(config.YOLO_ONNX_PATH, dtype=np.uint8))
            self.backend = "yolo_onnx"
            return

        if os.path.exists(config.SSD_PROTOTXT_PATH) and os.path.exists(
            config.SSD_CAFFEMODEL_PATH
        ):
            self.net = cv2.dnn.readNetFromCaffe(
                config.SSD_PROTOTXT_PATH, config.SSD_CAFFEMODEL_PATH
            )
            self.backend = "mobilenet_ssd"
            return

        # No weights found on lab PC: use lightweight contour fallback so webcam works
        self.backend = "contour_fallback"

    def set_mock_mode(self, enabled: bool) -> None:
        """Toggle between mock synthetic detections and live camera detection."""
        self.use_mock = enabled
        self.smoother.reset()
        if enabled:
            self.backend = "mock"
            self._mock_start_t = time.perf_counter()
        else:
            self._init_dnn_backend()

    def cycle_mock_objects(self) -> Tuple[str, str]:
        """Cycle Player 1 / Player 2 mock object classes for testing matchups."""
        classes = list(config.ALLOWED_CLASSES)
        idx1 = (classes.index(self._mock_p1_class) + 1) % len(classes)
        idx2 = (classes.index(self._mock_p2_class) + 2) % len(classes)
        self._mock_p1_class = classes[idx1]
        self._mock_p2_class = classes[idx2]
        self.smoother.reset()
        return self._mock_p1_class, self._mock_p2_class

    def toggle_mock_evolution_object(self) -> bool:
        """Toggle an extra Player 1 object in mock mode to demonstrate evolution."""
        self._mock_p1_extra = not self._mock_p1_extra
        return self._mock_p1_extra

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run object detection on a BGR frame, filter to ALLOWED_CLASSES,
        and apply temporal label smoothing.
        """
        if frame is None or frame.size == 0:
            return []

        if self.use_mock or self.backend == "mock":
            raw_detections = self._detect_mock(frame)
        elif self.backend == "yolo_onnx" and self.net is not None:
            raw_detections = self._detect_yolo_onnx(frame)
        elif self.backend == "mobilenet_ssd" and self.net is not None:
            raw_detections = self._detect_mobilenet_ssd(frame)
        else:
            raw_detections = self._detect_contour_fallback(frame)

        mapped_detections = []
        for det in raw_detections:
            mapped = config.CONFUSABLE_CLASSES.get(det.class_name, det.class_name)
            if mapped in config.ALLOWED_CLASSES:
                mapped_detections.append(Detection(mapped, det.confidence, det.bbox))
        return self.smoother.smooth_detections(mapped_detections, frame.shape[1])

    # ------------------------------------------------------------------
    # Backend Implementations
    # ------------------------------------------------------------------
    def _detect_yolo_onnx(self, frame: np.ndarray) -> List[Detection]:
        """Vectorized YOLOv5 ONNX inference via cv2.dnn."""
        assert self.net is not None
        h, w = frame.shape[:2]
        # Brighten only very dark frames; preserve the original for rendering/HSV.
        mean_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        if 1 < mean_luma < 60:
            gamma = 0.60
            lut = np.array([round(255 * (v / 255) ** gamma) for v in range(256)], dtype=np.uint8)
            frame = cv2.LUT(frame, lut)
        # YOLOv5 expects aspect-preserving letterbox input, not a stretched frame.
        scale = min(640 / w, 640 / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        pad_x, pad_y = (640 - nw) // 2, (640 - nh) // 2
        resized = cv2.resize(frame, (nw, nh))
        padded = cv2.copyMakeBorder(resized, pad_y, 640-nh-pad_y,
                                   pad_x, 640-nw-pad_x, cv2.BORDER_CONSTANT,
                                   value=(114, 114, 114))
        blob = cv2.dnn.blobFromImage(
            padded, scalefactor=1 / 255.0, size=(640, 640), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        outputs = self.net.forward()[0]  # (25200, 85)

        # Vectorized confidence filtering
        obj_mask = outputs[:, 4] >= self.conf_threshold
        candidates = outputs[obj_mask]
        if candidates.shape[0] == 0:
            return []

        scores = candidates[:, 5:]
        class_ids_arr = np.argmax(scores, axis=1)
        cls_confs = scores[np.arange(candidates.shape[0]), class_ids_arr] * candidates[:, 4]

        conf_mask = cls_confs >= self.conf_threshold
        candidates = candidates[conf_mask]
        class_ids_arr = class_ids_arr[conf_mask]
        cls_confs = cls_confs[conf_mask]
        if candidates.shape[0] == 0:
            return []

        x_factor = w / nw
        y_factor = h / nh
        cx = candidates[:, 0]
        cy = candidates[:, 1]
        bw = candidates[:, 2]
        bh = candidates[:, 3]

        lefts = ((cx - 0.5 * bw - pad_x) * x_factor).astype(int)
        tops = ((cy - 0.5 * bh - pad_y) * y_factor).astype(int)
        widths = (bw * x_factor).astype(int)
        heights = (bh * y_factor).astype(int)

        boxes = [[int(l), int(t), int(bw_), int(bh_)] for l, t, bw_, bh_ in zip(lefts, tops, widths, heights)]
        confidences = [float(c) for c in cls_confs]
        class_ids = [int(cid) for cid in class_ids_arr]

        indices = []
        for cid in sorted(set(class_ids)):
            group = [i for i, c in enumerate(class_ids) if c == cid]
            kept = cv2.dnn.NMSBoxes([boxes[i] for i in group], [confidences[i] for i in group], self.conf_threshold, self.nms_threshold)
            indices.extend(group[int(i)] for i in np.asarray(kept).flatten())
        results: List[Detection] = []
        if len(indices) > 0:
            for i in np.array(indices).flatten():
                x, y, bw_, bh_ = boxes[i]
                cid = class_ids[i]
                label = self.coco_labels[cid] if cid < len(self.coco_labels) else "unknown"
                bbox: BBox = (max(0, x), max(0, y), min(w - 1, x + bw_), min(h - 1, y + bh_))
                if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                    results.append(Detection(class_name=label, confidence=confidences[i], bbox=bbox))
        return results

    def _detect_mobilenet_ssd(self, frame: np.ndarray) -> List[Detection]:
        """MobileNet-SSD Caffe inference via cv2.dnn."""
        assert self.net is not None
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        detections = self.net.forward()
        results: List[Detection] = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.conf_threshold:
                continue
            cid = int(detections[0, 0, i, 1])
            label = self.coco_labels[cid] if cid < len(self.coco_labels) else "unknown"
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            results.append(
                Detection(
                    class_name=label,
                    confidence=conf,
                    bbox=(max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)),
                )
            )
        return results

    def _detect_contour_fallback(self, frame: np.ndarray) -> List[Detection]:
        """
        Lightweight Lab fallback when no DNN weights are installed.
        Finds the largest distinct foreground contour on the left and right halves
        and maps them to allowed classes so the live webcam demo still runs.
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        edges = cv2.Canny(blurred, 45, 130)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_left: Optional[Tuple[int, BBox]] = None
        best_right: Optional[Tuple[int, BBox]] = None
        min_area = (w * h) * 0.015

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            bbox: BBox = (x, y, x + bw, y + bh)
            cx = x + bw * 0.5
            if cx < w * config.PLAYER_SPLIT_RATIO:
                if best_left is None or area > best_left[0]:
                    best_left = (int(area), bbox)
            else:
                if best_right is None or area > best_right[0]:
                    best_right = (int(area), bbox)

        results: List[Detection] = []
        if best_left is not None:
            results.append(Detection(class_name="cup", confidence=0.78, bbox=best_left[1]))
        if best_right is not None:
            results.append(Detection(class_name="bottle", confidence=0.76, bbox=best_right[1]))
        return results

    def _detect_mock(self, frame: np.ndarray) -> List[Detection]:
        """
        Generate smooth, realistic synthetic desk detections and draw
        simple object silhouettes onto the frame so the demo looks alive.
        """
        h, w = frame.shape[:2]
        t = time.perf_counter() - self._mock_start_t

        # Player 1 object gently bobbing on the left
        p1_cx = int(w * 0.24 + math.sin(t * 1.1) * 38)
        p1_cy = int(h * 0.62 + math.cos(t * 0.8) * 18)
        p1_bbox: BBox = (p1_cx - 65, p1_cy - 75, p1_cx + 65, p1_cy + 75)

        # Player 2 object gently bobbing on the right
        p2_cx = int(w * 0.76 + math.cos(t * 1.0) * 35)
        p2_cy = int(h * 0.62 + math.sin(t * 0.9) * 18)
        p2_bbox: BBox = (p2_cx - 65, p2_cy - 75, p2_cx + 65, p2_cy + 75)

        # Draw mock desk objects onto the frame so visual tracking is obvious
        self._draw_mock_prop(frame, p1_bbox, self._mock_p1_class, shiny=True)
        self._draw_mock_prop(frame, p2_bbox, self._mock_p2_class, shiny=False)

        detections = [
            Detection(class_name=self._mock_p1_class, confidence=0.92, bbox=p1_bbox),
            Detection(class_name=self._mock_p2_class, confidence=0.89, bbox=p2_bbox),
        ]

        if self._mock_p1_extra:
            ex_cx = p1_cx + 115
            ex_cy = p1_cy + 10
            ex_bbox: BBox = (ex_cx - 48, ex_cy - 60, ex_cx + 48, ex_cy + 60)
            self._draw_mock_prop(frame, ex_bbox, "banana", shiny=False)
            detections.append(Detection(class_name="banana", confidence=0.87, bbox=ex_bbox))

        return detections

    @staticmethod
    def _draw_mock_prop(frame: np.ndarray, bbox: BBox, class_name: str, shiny: bool) -> None:
        """Render a simple desk object silhouette in mock mode."""
        x1, y1, x2, y2 = bbox
        stats = config.MONSTER_STATS.get(class_name, {})
        color = stats.get("color_bgr", (180, 180, 180))
        if shiny:
            # High-saturation gold/cyan tint so p08_rare_monsters detects it naturally
            color = (30, 225, 255)
        cv2.rectangle(frame, (x1 + 10, y1 + 20), (x2 - 10, y2 - 5), color, -1)
        cv2.rectangle(frame, (x1 + 10, y1 + 20), (x2 - 10, y2 - 5), (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"[{class_name}]",
            (x1 + 12, y2 - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            2,
        )
