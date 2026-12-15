"""
modules/p06_evolution.py - Proximity Fusion & Evolution (Student 6)
===================================================================
Detects when a player places two objects close together on their side of the
desk for `EVOLUTION_HOLD_FRAMES` consecutive frames, fusing them into a single
evolved `TrackedObject` with boosted stats (`EVOLUTION_STAT_MULTIPLIER`).

Data Contract:
    Input:  `List[TrackedObject]`
    Output: `List[TrackedObject]` (fused evolved object replaces the pair)
"""

from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

import config
from config import BBox, TrackedObject


class EvolutionDetector:
    """
    Proximity-based monster fusion detector for same-player object pairs.
    """

    def __init__(
        self,
        proximity_px: float = config.EVOLUTION_PROXIMITY_PX,
        hold_frames: int = config.EVOLUTION_HOLD_FRAMES,
    ) -> None:
        self.proximity_px = proximity_px
        self.hold_frames = max(1, hold_frames)
        self._pair_counters: Dict[Tuple[int, int], int] = {}

    def reset(self) -> None:
        """Reset proximity hold counters."""
        self._pair_counters.clear()

    def process(self, tracks: List[TrackedObject]) -> List[TrackedObject]:
        """
        Check each player's objects for sustained proximity. If two objects
        stay within `proximity_px` for `hold_frames`, fuse them into an evolved
        TrackedObject.
        """
        by_player: Dict[int, List[TrackedObject]] = {1: [], 2: []}
        for t in tracks:
            by_player.setdefault(t.player_id, []).append(t)

        output: List[TrackedObject] = []
        active_pairs: Set[Tuple[int, int]] = set()

        for pid, p_tracks in by_player.items():
            if len(p_tracks) < 2:
                output.extend(p_tracks)
                continue

            # Find closest pair for this player
            best_pair: Tuple[TrackedObject, TrackedObject] | None = None
            best_dist = float("inf")
            for i in range(len(p_tracks)):
                for j in range(i + 1, len(p_tracks)):
                    t1, t2 = p_tracks[i], p_tracks[j]
                    if t1.missed_count or t2.missed_count:
                        continue
                    dist = math.hypot(
                        t1.centroid[0] - t2.centroid[0],
                        t1.centroid[1] - t2.centroid[1],
                    )
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (t1, t2)

            if best_pair is not None and best_dist <= self.proximity_px:
                t1, t2 = best_pair
                pair_key = (min(t1.track_id, t2.track_id), max(t1.track_id, t2.track_id))
                active_pairs.add(pair_key)
                self._pair_counters[pair_key] = self._pair_counters.get(pair_key, 0) + 1

                if self._pair_counters[pair_key] >= self.hold_frames:
                    merged_bbox: BBox = (
                        min(t1.bbox[0], t2.bbox[0]),
                        min(t1.bbox[1], t2.bbox[1]),
                        max(t1.bbox[2], t2.bbox[2]),
                        max(t1.bbox[3], t2.bbox[3]),
                    )
                    merged_cx = (merged_bbox[0] + merged_bbox[2]) * 0.5
                    merged_cy = (merged_bbox[1] + merged_bbox[3]) * 0.5
                    evolved = TrackedObject(
                        track_id=t1.track_id,
                        player_id=pid,
                        class_name=t1.class_name,
                        confidence=max(t1.confidence, t2.confidence),
                        bbox=merged_bbox,
                        centroid=(merged_cx, merged_cy),
                        missed_count=min(t1.missed_count, t2.missed_count),
                        is_rare=t1.is_rare or t2.is_rare,
                        is_evolved=True,
                        fused_from=[t1.class_name, t2.class_name],
                    )
                    output.append(evolved)
                    # Keep any remaining non-fused tracks for this player
                    for t in p_tracks:
                        if t.track_id not in (t1.track_id, t2.track_id):
                            output.append(t)
                    continue

            output.extend(p_tracks)

        # Decay stale pair counters
        stale = [k for k in self._pair_counters if k not in active_pairs]
        for k in stale:
            del self._pair_counters[k]

        return output
