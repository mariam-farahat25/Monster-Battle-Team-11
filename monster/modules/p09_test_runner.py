"""
modules/p09_test_runner.py - Offline Accuracy & Stability Evaluator (Student 9)
=============================================================================
Evaluates synthetic detections (not actual camera images or YOLO accuracy) across 15 objects in 20 positions against
`data/ground_truth.csv`, reporting:
  - Detection / classification accuracy (%)
  - Flicker rate (% of frames where a tracked object dropped or swapped class)
  - Jump rate (% of frames where track_id jumped unexpectedly)

Run standalone:
    python -m modules.p09_test_runner
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

import config
from config import BBox, Detection
from modules.p01_object_finder import LabelSmoother
from modules.p02_object_tracker import ObjectTracker, compute_iou


def generate_ground_truth_csv(
    csv_path: str = config.GROUND_TRUTH_CSV_PATH,
    num_objects: int = 15,
    num_positions: int = 20,
) -> str:
    """
    Create a deterministic 15-object x 20-position ground_truth.csv if missing,
    so the evaluation suite can run out-of-the-box on any lab PC.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    classes = list(config.ALLOWED_CLASSES)
    fieldnames = [
        "object_id",
        "position_id",
        "player_id",
        "class_name",
        "x1",
        "y1",
        "x2",
        "y2",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for obj_idx in range(1, num_objects + 1):
            cls_name = classes[(obj_idx - 1) % len(classes)]
            player_id = 1 if obj_idx % 2 == 1 else 2
            base_x = 180 if player_id == 1 else 820
            base_y = 260 + ((obj_idx % 3) * 45)
            for pos_idx in range(1, num_positions + 1):
                # Smooth linear + sinusoidal trajectory across 20 positions
                dx = (pos_idx - 1) * 10
                dy = int(np.sin(pos_idx * 0.4) * 20)
                x1 = base_x + dx
                y1 = base_y + dy
                x2 = x1 + 110
                y2 = y1 + 130
                writer.writerow(
                    {
                        "object_id": obj_idx,
                        "position_id": pos_idx,
                        "player_id": player_id,
                        "class_name": cls_name,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )
    return csv_path


def run_offline_evaluation(
    csv_path: str = config.GROUND_TRUTH_CSV_PATH,
) -> Dict[str, float]:
    """
    Simulate detector noise (occasional drops and brief wrong labels)
    across the 15x20 ground_truth.csv dataset
    and measure accuracy, flicker rate, and ID jump rate.
    """
    if not os.path.exists(csv_path):
        generate_ground_truth_csv(csv_path)

    rows_by_object: Dict[int, List[Dict[str, str]]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_by_object.setdefault(int(row["object_id"]), []).append(row)
    if not rows_by_object:
        raise ValueError("Ground truth is empty")
    by_player = {1: [], 2: []}
    for oid, seq in sorted(rows_by_object.items()):
        seq.sort(key=lambda r: int(r["position_id"]))
        by_player[int(seq[0]["player_id"])].append(seq)
    # Run left and right objects together rather than resetting for every object.
    # The final unpaired object is evaluated alone.
    from itertools import zip_longest
    total = correct = flicker = jumps = raw_correct = false_tracks = 0
    rng = np.random.default_rng(seed=2026)
    for left, right in zip_longest(by_player[1], by_player[2]):
        tracker = ObjectTracker()
        smoother = LabelSmoother()
        identities = {}
        for pair in zip_longest(left or [], right or []):
            truth = []
            detections = []
            for row in pair:
                if row is None:
                    continue
                oid = int(row["object_id"])
                pid = int(row["player_id"])
                label = row["class_name"]
                box = tuple(int(row[k]) for k in ("x1", "y1", "x2", "y2"))
                truth.append((oid, pid, label, box))
                dropped = int(row["position_id"]) > 1 and rng.random() < .05
                if dropped:
                    continue
                noisy = label
                if int(row["position_id"]) > 3 and rng.random() < .05:
                    noisy = config.ALLOWED_CLASSES[(config.ALLOWED_CLASSES.index(label)+1) % len(config.ALLOWED_CLASSES)]
                raw_correct += int(noisy == label)
                detections.append(Detection(noisy, .88, box))
            rng.shuffle(detections)
            tracks = tracker.update(smoother.smooth_detections(detections, config.FRAME_WIDTH))
            remaining = list(tracks)
            for oid, pid, label, box in truth:
                total += 1
                match = max(remaining, key=lambda t: compute_iou(t.bbox, box), default=None)
                if match is None or compute_iou(match.bbox, box) < .5:
                    flicker += 1
                    continue
                remaining.remove(match)
                if match.class_name == label:
                    correct += 1
                else:
                    flicker += 1
                previous_id = identities.get(oid)
                if match.player_id != pid or (previous_id is not None and match.track_id != previous_id):
                    jumps += 1
                identities[oid] = match.track_id
            false_tracks += len(remaining)
    return {
        "objects_tested": float(len(rows_by_object)),
        "total_frames": float(total),  # object-position observations, not unique camera frames
        "accuracy_pct": 100.0 * correct / total,
        "flicker_rate_pct": 100.0 * flicker / total,
        "jump_rate_pct": 100.0 * jumps / total,
        "synthetic_input_accuracy_pct": 100.0 * raw_correct / total,
        "unmatched_tracks": float(false_tracks),
    }


if __name__ == "__main__":
    metrics = run_offline_evaluation()
    print("=== SYNTHETIC tracking evaluation (not real YOLO accuracy) ===")
    print(f"Objects: {int(metrics['objects_tested'])}; observations: {int(metrics['total_frames'])}")
    print(f"Injected input accuracy: {metrics['synthetic_input_accuracy_pct']:.2f}%")
    print(f"Tracked accuracy (label + IoU >= 0.5): {metrics['accuracy_pct']:.2f}%")
    print(f"Flicker / incorrect output: {metrics['flicker_rate_pct']:.2f}%")
    print(f"ID / ownership jump rate: {metrics['jump_rate_pct']:.2f}%")
    print(f"Unmatched tracks: {int(metrics['unmatched_tracks'])}")
    ok = metrics['accuracy_pct'] > 90 and metrics['flicker_rate_pct'] < 10 and metrics['jump_rate_pct'] == 0
    print("Synthetic plan targets:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)
