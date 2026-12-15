"""
modules/p03_game_rules.py - Turn-Based Battle State Machine (Student 3)
======================================================================
Manages clean transitions across:
  WAITING_FOR_PLAYERS -> PLAYER_1_TURN -> ANIMATING_ATTACK -> PLAYER_2_TURN -> GAME_OVER

Handles keyboard actions (`1: Splash/Attack`, `2: Guard`, `3: Heal`),
synchronizes active `MonsterInstance`s with tracked desk objects, and
exposes animation progress for `p05_monster_artist.py`.

Data Contract:
    Input:  `List[TrackedObject]`, keyboard key (`int`), current timestamp (`float`)
    Output: `BattleSnapshot` (state, p1_monster, p2_monster, animation info, banner)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import config
from config import MonsterInstance, TrackedObject
from modules.p04_battle_balance import build_monster_from_track, calculate_damage


@dataclass
class AnimationState:
    """Active visual effect state during ANIMATING_ATTACK."""
    attacker_player_id: int
    defender_player_id: int
    action_type: str  # "attack", "guard", "heal"
    progress: float   # 0.0 -> 1.0
    value: int        # Damage dealt or HP healed
    is_crit: bool = False


@dataclass
class BattleSnapshot:
    """Read-only snapshot consumed by p05_monster_artist and main.py."""
    state: str
    p1: Optional[MonsterInstance]
    p2: Optional[MonsterInstance]
    active_player: int
    turn_number: int
    status_message: str
    winner_player_id: Optional[int]
    animation: Optional[AnimationState]


class GameRulesEngine:
    """Turn-based battle state machine controller."""

    def __init__(self) -> None:
        self.state: str = config.STATE_WAITING_FOR_PLAYERS
        self.p1: Optional[MonsterInstance] = None
        self.p2: Optional[MonsterInstance] = None
        self.active_player: int = 1
        self.next_player_after_anim: int = 2
        self.turn_number: int = 1
        self.winner_player_id: Optional[int] = None
        self.status_message: str = "Place 1 object on Left (P1) and 1 on Right (P2)"

        self._players_present = False
        self._anim_start_t: float = 0.0
        self._anim_data: Optional[AnimationState] = None

    def reset(self) -> None:
        """Reset battle to WAITING_FOR_PLAYERS."""
        self.state = config.STATE_WAITING_FOR_PLAYERS
        self.p1 = None
        self.p2 = None
        self.active_player = 1
        self.next_player_after_anim = 2
        self.turn_number = 1
        self.winner_player_id = None
        self._anim_data = None
        self._players_present = False
        self.status_message = "Battle reset! Place objects for P1 (Left) & P2 (Right)."

    def _pick_primary_track(
        self, tracks: List[TrackedObject], player_id: int
    ) -> Optional[TrackedObject]:
        """Select the primary tracked object for `player_id` (prefer evolved/lowest missed)."""
        candidates = [t for t in tracks if t.player_id == player_id and t.missed_count == 0]
        if not candidates:
            return None
        candidates.sort(key=lambda t: (not t.is_evolved, t.missed_count, -t.confidence))
        return candidates[0]

    def _sync_monster_with_track(
        self, current: Optional[MonsterInstance], track: Optional[TrackedObject], player_id: int
    ) -> Optional[MonsterInstance]:
        """Keep monster HP/guard intact while updating bbox, rare, or evolved upgrades."""
        if track is None:
            return current if self.state != config.STATE_WAITING_FOR_PLAYERS else None

        if current is None or (
            self.state == config.STATE_WAITING_FOR_PLAYERS
            and current.species_key != track.class_name
        ):
            return build_monster_from_track(track)

        # Update live bounding box and track ID
        current.bbox = track.bbox
        current.track_id = track.track_id

        # Match the displayed monster to the current species and variant.
        # Preserve the health ratio on change; never revive a defeated monster.
        if (track.class_name != current.species_key or
            track.is_evolved != current.is_evolved or
            track.is_rare != current.is_rare):
            hp_ratio = current.hp / max(1, current.max_hp)
            upgraded = build_monster_from_track(track)
            upgraded.hp = 0 if current.hp <= 0 else min(upgraded.max_hp, max(1, int(round(upgraded.max_hp * hp_ratio))))
            upgraded.is_guarding = current.is_guarding
            return upgraded

        return current

    def update(
        self, tracks: List[TrackedObject], now: Optional[float] = None
    ) -> BattleSnapshot:
        """Advance state machine and synchronize monsters with tracked objects."""
        t = now if now is not None else time.perf_counter()

        p1_track = self._pick_primary_track(tracks, 1)
        p2_track = self._pick_primary_track(tracks, 2)

        self._players_present = p1_track is not None and p2_track is not None
        if self.state != config.STATE_GAME_OVER:
            self.p1 = self._sync_monster_with_track(self.p1, p1_track, 1)
            self.p2 = self._sync_monster_with_track(self.p2, p2_track, 2)

        if self.state == config.STATE_WAITING_FOR_PLAYERS:
            if self.p1 is not None and self.p2 is not None:
                self.active_player = 1 if self.p1.speed >= self.p2.speed else 2
                self.state = (
                    config.STATE_PLAYER_1_TURN
                    if self.active_player == 1
                    else config.STATE_PLAYER_2_TURN
                )
                first_name = self.p1.display_name if self.active_player == 1 else self.p2.display_name
                self.status_message = (
                    f"Battle Start! P{self.active_player} ({first_name}) goes first!"
                )
            else:
                missing = []
                if self.p1 is None:
                    missing.append("P1 (Left)")
                if self.p2 is None:
                    missing.append("P2 (Right)")
                self.status_message = f"Waiting for players: place object for {' & '.join(missing)}"

        elif self.state == config.STATE_ANIMATING_ATTACK and self._anim_data is not None:
            elapsed = t - self._anim_start_t
            progress = min(1.0, elapsed / config.ATTACK_ANIMATION_DURATION)
            self._anim_data.progress = progress

            if progress >= 1.0:
                self._anim_data = None
                if self.p1 is not None and self.p1.hp <= 0:
                    self.state = config.STATE_GAME_OVER
                    self.winner_player_id = 2
                    self.status_message = f"GAME OVER! P2 ({self.p2.display_name if self.p2 else 'P2'}) Wins! Press [R] to rematch."
                elif self.p2 is not None and self.p2.hp <= 0:
                    self.state = config.STATE_GAME_OVER
                    self.winner_player_id = 1
                    self.status_message = f"GAME OVER! P1 ({self.p1.display_name if self.p1 else 'P1'}) Wins! Press [R] to rematch."
                else:
                    self.active_player = self.next_player_after_anim
                    self.turn_number += 1
                    self.state = (
                        config.STATE_PLAYER_1_TURN
                        if self.active_player == 1
                        else config.STATE_PLAYER_2_TURN
                    )
                    actor = self.p1 if self.active_player == 1 else self.p2
                    aname = actor.display_name if actor else f"P{self.active_player}"
                    self.status_message = f"Turn {self.turn_number}: P{self.active_player} ({aname}) - [1] Attack [2] Guard [3] Heal"

        if self.state in (config.STATE_PLAYER_1_TURN, config.STATE_PLAYER_2_TURN):
            if not self._players_present:
                self.status_message = "Paused: place both objects back to continue."
            elif self.status_message.startswith("Paused:"):
                self.status_message = f"Turn {self.turn_number}: P{self.active_player} - [1] Attack [2] Guard [3] Heal"

        return BattleSnapshot(
            state=self.state,
            p1=self.p1,
            p2=self.p2,
            active_player=self.active_player,
            turn_number=self.turn_number,
            status_message=self.status_message,
            winner_player_id=self.winner_player_id,
            animation=self._anim_data,
        )

    def handle_action(self, action_key: str, now: Optional[float] = None) -> bool:
        """
        Process player keyboard input ('1', '2', or '3') during a player's turn.
        Returns True if the action was accepted.
        """
        if self.state not in (config.STATE_PLAYER_1_TURN, config.STATE_PLAYER_2_TURN):
            return False
        if not self._players_present or self.p1 is None or self.p2 is None:
            return False
        if action_key not in ("1", "2", "3"):
            return False

        t = now if now is not None else time.perf_counter()
        attacker = self.p1 if self.active_player == 1 else self.p2
        defender = self.p2 if self.active_player == 1 else self.p1
        attacker.is_guarding = False

        if action_key == "1":
            dmg, is_crit, elem_mult = calculate_damage(attacker, defender)
            defender.hp = max(0, defender.hp - dmg)
            defender.is_guarding = False
            crit_tag = " CRIT!" if is_crit else ""
            elem_tag = " SUPER!" if elem_mult > 1.0 else ""
            self.status_message = (
                f"P{attacker.player_id} {attacker.display_name} used Splash Attack! "
                f"-{dmg} HP{crit_tag}{elem_tag}"
            )
            self._anim_data = AnimationState(
                attacker_player_id=attacker.player_id,
                defender_player_id=defender.player_id,
                action_type="attack",
                progress=0.0,
                value=dmg,
                is_crit=is_crit,
            )

        elif action_key == "2":
            attacker.is_guarding = True
            self.status_message = (
                f"P{attacker.player_id} {attacker.display_name} raised Guard!"
            )
            self._anim_data = AnimationState(
                attacker_player_id=attacker.player_id,
                defender_player_id=attacker.player_id,
                action_type="guard",
                progress=0.0,
                value=0,
            )

        elif action_key == "3":
            heal_amt = max(8, int(round(attacker.max_hp * config.HEAL_FRACTION_OF_MAX_HP)))
            attacker.hp = min(attacker.max_hp, attacker.hp + heal_amt)
            self.status_message = (
                f"P{attacker.player_id} {attacker.display_name} healed +{heal_amt} HP!"
            )
            self._anim_data = AnimationState(
                attacker_player_id=attacker.player_id,
                defender_player_id=attacker.player_id,
                action_type="heal",
                progress=0.0,
                value=heal_amt,
            )

        self.next_player_after_anim = 2 if self.active_player == 1 else 1
        self._anim_start_t = t
        self.state = config.STATE_ANIMATING_ATTACK
        return True
