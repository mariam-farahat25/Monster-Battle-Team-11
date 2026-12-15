"""
modules/p02_object_tracker.py - Multi-Object Tracker (Student 2)
===============================================================
Assigns persistent `track_id`s and `player_id`s (Player 1 Left vs Player 2 Right).
Uses combined centroid distance + IoU matching so:
  - Spatial matching favors stable identity and ownership; ambiguous occlusion can still cause swaps.
  - Brief detection drops (`missed_count <= MAX_MISSED_FRAMES`) keep the
    monster alive without flickering.

Data Contract:
    Input:  `List[Detection]` from p01_object_finder, plus `frame_width: int`
    Output: `List[TrackedObject]`
"""

from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

import config
from config import BBox, Detection, TrackedObject


def compute_centroid(bbox: BBox) -> Tuple[float, float]:
    """Return (cx, cy) center of a bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


class ObjectTracker:
    """
    Centroid + IoU multi-object tracker with missed-frame survival.
    """

    def __init__(
        self,
        max_missed: int = config.MAX_MISSED_FRAMES,
        max_dist: float = config.MAX_CENTROID_DIST,
        min_iou: float = config.MIN_MATCH_IOU,
    ) -> None:
        self.max_missed = max_missed
        self.max_dist = max_dist
        self.min_iou = min_iou
        self._next_id: int = 1
        self._tracks: Dict[int, TrackedObject] = {}

    def reset(self) -> None:
        """Clear all active tracks."""
        self._tracks.clear()
        # IDs remain unique for the lifetime of this tracker.

    def update(
        self, detections: List[Detection], frame_width: int = config.FRAME_WIDTH
    ) -> List[TrackedObject]:
        """
        Match incoming detections to existing tracks, update positions,
        increment `missed_count` for unmatched tracks, and prune expired ones.
        """
        split_x = frame_width * config.PLAYER_SPLIT_RATIO
        matched_track_ids: Set[int] = set()
        matched_det_indices: Set[int] = set()

        # Build candidate (cost, track_id, det_idx) pairs across the frame
        candidates: List[Tuple[float, int, int]] = []
        for tid, track in self._tracks.items():
            for d_idx, det in enumerate(detections):
                dcx, dcy = compute_centroid(det.bbox)
                det_player = 1 if dcx < split_x else 2
                dist = math.hypot(dcx - track.centroid[0], dcy - track.centroid[1])
                iou = compute_iou(det.bbox, track.bbox)

                if dist <= self.max_dist or iou >= self.min_iou:
                    # Lower cost is better: penalize distance, reward IoU
                    # Preserve identity across the divider; favor same-class and same-side matches.
                    cost = dist - (iou * 80.0) + (35 if det.class_name != track.class_name else 0) + (12 if det_player != track.player_id else 0)
                    candidates.append((cost, tid, d_idx))

        # Greedy one-to-one assignment sorted by lowest cost
        candidates.sort(key=lambda item: item[0])
        for _, tid, d_idx in candidates:
            if tid in matched_track_ids or d_idx in matched_det_indices:
                continue
            det = detections[d_idx]
            dcx, dcy = compute_centroid(det.bbox)
            track = self._tracks[tid]
            if track.class_name != det.class_name:
                track.is_rare = False
                track.is_evolved = False
                track.fused_from = []
            track.class_name = det.class_name
            track.confidence = det.confidence
            track.bbox = det.bbox
            track.centroid = (dcx, dcy)
            track.missed_count = 0
            matched_track_ids.add(tid)
            matched_det_indices.add(d_idx)

        # Age unmatched tracks and prune expired ones
        expired: List[int] = []
        for tid, track in self._tracks.items():
            if tid not in matched_track_ids:
                track.missed_count += 1
                if track.missed_count > self.max_missed:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx in matched_det_indices:
                continue
            dcx, dcy = compute_centroid(det.bbox)
            player_id = 1 if dcx < split_x else 2
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = TrackedObject(
                track_id=tid,
                player_id=player_id,
                class_name=det.class_name,
                confidence=det.confidence,
                bbox=det.bbox,
                centroid=(dcx, dcy),
                missed_count=0,
            )

        return list(self._tracks.values())
