"""
modules/p07_collection.py - Persistent Pokédex Collection (Student 7)
=======================================================================
Tracks discovered monsters per player across sessions and persists them to
both `data/pokedex.json` and `data/pokedex.csv`.

Data Contract:
    Input:  `List[TrackedObject]` or winning `player_id` + `MonsterInstance`
    Output: Persistent JSON & CSV files + in-memory summary counts
"""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, List

import config
from config import MonsterInstance, TrackedObject


class PokedexCollection:
    """Persistent per-player monster discovery & win tracker."""

    def __init__(
        self,
        json_path: str = config.POKEDEX_JSON_PATH,
        csv_path: str = config.POKEDEX_CSV_PATH,
    ) -> None:
        self.json_path = json_path
        self.csv_path = csv_path
        self.entries: Dict[str, Dict[str, object]] = {}
        self._seen_tracks_this_session: set[tuple[int, str, bool, bool]] = set()
        self.load()

    def load(self) -> None:
        """Load existing Pokédex entries from JSON if present."""
        if os.path.exists(self.json_path):
            try:
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.entries = data
            except (OSError, json.JSONDecodeError):
                self.entries = {}

    def save(self) -> None:
        """Persist Pokédex to both JSON and CSV."""
        os.makedirs(os.path.dirname(self.json_path) or ".", exist_ok=True)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)

        os.makedirs(os.path.dirname(self.csv_path) or ".", exist_ok=True)
        fieldnames = [
            "entry_key",
            "player_id",
            "species_key",
            "display_name",
            "is_rare",
            "is_evolved",
            "times_seen",
            "wins",
            "last_seen",
        ]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for key, row in sorted(self.entries.items()):
                writer.writerow({"entry_key": key, **row})

    @staticmethod
    def _make_key(player_id: int, species: str, is_rare: bool, is_evolved: bool) -> str:
        return f"P{player_id}:{species}:rare={int(is_rare)}:evo={int(is_evolved)}"

    def record_tracks(self, tracks: List[TrackedObject]) -> bool:
        """
        Record newly seen tracked monsters for the current session.
        Returns True if the Pokédex changed and was saved.
        """
        changed = False
        now_str = time.strftime("%Y-%m-%d %H:%M:%S")
        for t in tracks:
            if t.missed_count:
                continue
            sig = (t.track_id, t.class_name, t.is_rare, t.is_evolved)
            if sig in self._seen_tracks_this_session:
                continue
            self._seen_tracks_this_session.add(sig)

            key = self._make_key(t.player_id, t.class_name, t.is_rare, t.is_evolved)
            base = config.MONSTER_STATS.get(t.class_name, config.MONSTER_STATS["cup"])
            name = str(base["evolved_name"] if t.is_evolved else base["name"])
            if t.is_rare:
                name = f"Shiny {name}"

            if key not in self.entries:
                self.entries[key] = {
                    "player_id": t.player_id,
                    "species_key": t.class_name,
                    "display_name": name,
                    "is_rare": t.is_rare,
                    "is_evolved": t.is_evolved,
                    "times_seen": 1,
                    "wins": 0,
                    "last_seen": now_str,
                }
            else:
                self.entries[key]["times_seen"] = int(self.entries[key]["times_seen"]) + 1
                self.entries[key]["last_seen"] = now_str
            changed = True

        if changed:
            self.save()
        return changed

    def record_win(self, winner: MonsterInstance) -> None:
        """Increment win count for the victorious monster and save."""
        key = self._make_key(
            winner.player_id, winner.species_key, winner.is_rare, winner.is_evolved
        )
        if key in self.entries:
            self.entries[key]["wins"] = int(self.entries[key]["wins"]) + 1
            self.save()

    def total_discovered(self) -> int:
        """Return total unique monster variants discovered."""
        return len(self.entries)
