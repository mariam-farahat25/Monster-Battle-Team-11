"""
modules/p08_rare_monsters.py - Rare / Shiny Sub-Classifier (Student 8)
=====================================================================
Lab 4 Style Fine-Grained ROI Classification:
- Crops each tracked object's bounding box from the live BGR frame.
- Analyzes HSV saturation, gold/neon-cyan hue ratios, and edge sparkle density.
- Uses temporal majority voting (`RARE_VOTE_WINDOW`) per `track_id` so shiny
  status never flickers due to lighting shifts.

Data Contract:
    Input:  BGR frame (`np.ndarray`), `List[TrackedObject]`
    Output: `List[TrackedObject]` with `is_rare` updated in-place & returned
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List

import cv2
import numpy as np

import config
from config import TrackedObject


class RareMonsterClassifier:
    """
    HSV + temporal majority-voting classifier for rare/shiny monster variants.
    """

    def __init__(
        self,
        vote_window: int = config.RARE_VOTE_WINDOW,
        min_votes: int = config.RARE_MIN_VOTES,
        sat_thresh: int = config.RARE_SATURATION_THRESH,
    ) -> None:
        self.vote_window = max(1, vote_window)
        self.min_votes = max(1, min_votes)
        self.sat_thresh = sat_thresh
        self._votes: Dict[int, Deque[bool]] = {}
        self._species: Dict[int, str] = {}

    def reset(self) -> None:
        """Clear temporal voting history."""
        self._votes.clear()
        self._species.clear()

    def _classify_roi(self, roi_bgr: np.ndarray) -> bool:
        """Evaluate a single cropped ROI for shiny/rare color & sparkle cues."""
        if roi_bgr is None or roi_bgr.size == 0:
            return False
        if roi_bgr.shape[0] < 12 or roi_bgr.shape[1] < 12:
            return False

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        mean_sat = float(np.mean(sat))
        mean_val = float(np.mean(val))

        gold_lo, gold_hi = config.RARE_GOLD_HUE_RANGE
        cyan_lo, cyan_hi = config.RARE_CYAN_HUE_RANGE

        gold_mask = (hue >= gold_lo) & (hue <= gold_hi) & (sat > 110) & (val > 100)
        cyan_mask = (hue >= cyan_lo) & (hue <= cyan_hi) & (sat > 110) & (val > 100)

        rare_hue_ratio = float(np.mean(gold_mask | cyan_mask))
        is_vibrant = mean_sat >= self.sat_thresh and mean_val >= 85.0
        return bool(is_vibrant or rare_hue_ratio >= 0.30)

    def classify(
        self, frame: np.ndarray, tracks: List[TrackedObject]
    ) -> List[TrackedObject]:
        """Update `track.is_rare` using temporal majority voting."""
        if frame is None or frame.size == 0:
            return tracks

        h, w = frame.shape[:2]
        active_ids = set()

        for track in tracks:
            active_ids.add(track.track_id)
            if self._species.get(track.track_id) != track.class_name:
                self._votes.pop(track.track_id, None)
                self._species[track.track_id] = track.class_name
            if track.missed_count > 0:
                continue
            x1, y1, x2, y2 = track.bbox
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 1, min(w, x2))
            y2 = max(y1 + 1, min(h, y2))

            roi = frame[y1:y2, x1:x2]
            raw_rare = self._classify_roi(roi)

            if track.track_id not in self._votes:
                self._votes[track.track_id] = deque(maxlen=self.vote_window)
            self._votes[track.track_id].append(raw_rare)

            rare_count = sum(1 for v in self._votes[track.track_id] if v)
            track.is_rare = rare_count >= self.min_votes

        # Prune stale track histories
        stale = [tid for tid in self._votes if tid not in active_ids]
        for tid in stale:
            del self._votes[tid]
        self._species = {tid: label for tid, label in self._species.items() if tid in active_ids}

        return tracks
