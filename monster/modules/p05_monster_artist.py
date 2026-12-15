"""
modules/p05_monster_artist.py - RGBA Alpha-Blending & HUD Artist (Student 5)
============================================================================
Lab 8 Style Alpha-Blending Renderer:
- Loads 4-channel RGBA `.png` sprites from `assets/monsters/<species>.png`
  if available, or automatically generates distinct procedural RGBA sprites
  so the game works out-of-the-box with zero external image assets.
- Composites monsters smoothly above each tracked object's bounding box.
- Renders HP bars, Shiny/Evolved/Guard badges, attack projectile beams,
  and the top/bottom battle HUD.

Data Contract:
    Input:  BGR frame (`np.ndarray`), `List[TrackedObject]`, `BattleSnapshot`, `fps: float`
    Output: Annotated BGR frame (`np.ndarray`)
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from config import BBox, MonsterInstance, TrackedObject
from modules.p03_game_rules import AnimationState, BattleSnapshot


class MonsterArtist:
    """RGBA sprite loader, procedural fallback generator, and battle HUD renderer."""

    def __init__(self, assets_dir: str = config.ASSETS_DIR) -> None:
        self.assets_dir = assets_dir
        self._sprite_cache: Dict[Tuple[str, bool, bool], np.ndarray] = {}

    @staticmethod
    def _to_transparent_bgra(img: np.ndarray) -> np.ndarray:
        """
        Convert a loaded 3-channel BGR or 4-channel BGRA image to 4-channel BGRA.
        If the image has an opaque solid light/white background, flood-fill from
        the corners to create a clean alpha mask with feathered edges.
        """
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

        # If image already has transparency, ensure foreground body is crisp & solid (>= 89% opacity)
        if np.min(img[:, :, 3]) < 240:
            out = img.copy()
            fg_mask = out[:, :, 3] > 40
            out[:, :, 3] = np.where(fg_mask, np.maximum(out[:, :, 3], 230), 0).astype(np.uint8)
            return out

        bgr = img[:, :, :3].copy()
        h, w = bgr.shape[:2]
        mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        lo_diff = (10, 10, 10)
        up_diff = (10, 10, 10)
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY

        # Flood-fill from all four corners if they look like bright background
        for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if int(np.min(bgr[sy, sx])) >= 210:
                cv2.floodFill(bgr, mask, (sx, sy), (0, 0, 0), lo_diff, up_diff, flags)

        bg_mask = mask[1:-1, 1:-1]
        # Solid 230 (~90% opacity) for monster body, 0 for background (no blurry interior)
        fg_alpha = np.where(bg_mask == 0, 230, 0).astype(np.uint8)
        out = img.copy()
        out[:, :, 3] = fg_alpha
        return out

    @staticmethod
    def _boost_vibrancy(bgra: np.ndarray) -> np.ndarray:
        """Boost HSV saturation, contrast, and sharpness so 3D monsters are crisp & vivid."""
        out = bgra.copy()
        hsv = cv2.cvtColor(out[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.45, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.10 + 6.0, 0, 255)
        vivid_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Unsharp mask for crisp 3D scales, eyes, and wing edges (eliminates blur)
        gaussian = cv2.GaussianBlur(vivid_bgr, (0, 0), sigmaX=1.2)
        sharp_bgr = cv2.addWeighted(vivid_bgr, 1.40, gaussian, -0.40, 0)
        out[:, :, :3] = sharp_bgr
        return out

    def _get_sprite(
        self, species: str, is_rare: bool = False, is_evolved: bool = False
    ) -> np.ndarray:
        """Return a 220x220 BGRA sprite (loaded from PNG or procedurally generated)."""
        key = (species, is_rare, is_evolved)
        if key in self._sprite_cache:
            return self._sprite_cache[key]

        png_path = os.path.join(self.assets_dir, f"{species.replace(' ', '_')}.png")
        if os.path.exists(png_path):
            img = cv2.imdecode(np.fromfile(png_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim >= 2:
                bgra = self._to_transparent_bgra(img)
                bgra = self._boost_vibrancy(bgra)
                sprite = cv2.resize(bgra, (220, 220), interpolation=cv2.INTER_AREA)
                if is_evolved:
                    cv2.circle(sprite, (110, 110), 100, (200, 110, 255, 160), 6)
                if is_rare:
                    for sx, sy in ((32, 38), (186, 40), (180, 174)):
                        cv2.drawMarker(
                            sprite, (sx, sy), (0, 255, 255, 255), cv2.MARKER_STAR, 20, 2
                        )
                self._sprite_cache[key] = sprite
                return sprite

        sprite = self._generate_procedural_sprite(species, is_rare, is_evolved)
        self._sprite_cache[key] = sprite
        return sprite

    @staticmethod
    def _generate_procedural_sprite(
        species: str, is_rare: bool, is_evolved: bool
    ) -> np.ndarray:
        """Create a crisp 128x128 4-channel BGRA monster sprite with alpha mask."""
        canvas = np.zeros((128, 128, 4), dtype=np.uint8)
        stats = config.MONSTER_STATS.get(species, config.MONSTER_STATS["cup"])
        body_bgr = stats["color_bgr"]
        accent_bgr = stats["accent_bgr"]

        if is_rare:
            # Shiny golden-prismatic shift
            body_bgr = (40, 215, 255)
            accent_bgr = (255, 250, 170)

        body_bgra = (*body_bgr, 255)
        accent_bgra = (*accent_bgr, 255)
        outline_bgra = (20, 20, 30, 255)

        # Evolved aura ring
        if is_evolved:
            cv2.circle(canvas, (64, 66), 56, (180, 100, 255, 130), 6)

        # Distinct body silhouette per species
        if species == "cup":
            pts = np.array([[32, 42], [96, 42], [86, 106], [42, 106]], np.int32)
            cv2.fillPoly(canvas, [pts], body_bgra)
            cv2.polylines(canvas, [pts], True, outline_bgra, 3)
            cv2.ellipse(canvas, (64, 42), (32, 10), 0, 0, 360, accent_bgra, -1)
        elif species == "bottle":
            cv2.rectangle(canvas, (50, 24), (78, 44), accent_bgra, -1)
            cv2.rectangle(canvas, (38, 44), (90, 108), body_bgra, -1)
            cv2.rectangle(canvas, (38, 44), (90, 108), outline_bgra, 3)
        elif species == "book":
            cv2.rectangle(canvas, (30, 34), (98, 104), body_bgra, -1)
            cv2.rectangle(canvas, (30, 34), (98, 104), outline_bgra, 3)
            cv2.line(canvas, (64, 34), (64, 104), accent_bgra, 4)
        elif species == "banana":
            cv2.ellipse(canvas, (66, 68), (38, 22), -25, 20, 210, body_bgra, 18)
            cv2.ellipse(canvas, (66, 68), (38, 22), -25, 20, 210, outline_bgra, 2)
        elif species == "cell phone":
            cv2.rectangle(canvas, (38, 26), (90, 108), outline_bgra, -1)
            cv2.rectangle(canvas, (43, 34), (85, 96), body_bgra, -1)
            cv2.circle(canvas, (64, 102), 3, accent_bgra, -1)
        else:  # apple / default orb
            cv2.circle(canvas, (64, 70), 36, body_bgra, -1)
            cv2.circle(canvas, (64, 70), 36, outline_bgra, 3)
            cv2.ellipse(canvas, (72, 30), (12, 6), -30, 0, 360, (60, 200, 70, 255), -1)

        # Expressive monster eyes & mouth
        cv2.circle(canvas, (52, 64), 7, (255, 255, 255, 255), -1)
        cv2.circle(canvas, (76, 64), 7, (255, 255, 255, 255), -1)
        cv2.circle(canvas, (53, 64), 3, (15, 15, 25, 255), -1)
        cv2.circle(canvas, (77, 64), 3, (15, 15, 25, 255), -1)
        cv2.ellipse(canvas, (64, 82), (10, 5), 0, 0, 180, (255, 255, 255, 255), 2)

        # Rare sparkle stars
        if is_rare:
            for sx, sy in ((24, 30), (104, 32), (102, 94)):
                cv2.drawMarker(
                    canvas, (sx, sy), (0, 255, 255, 255), cv2.MARKER_STAR, 14, 2
                )

        return canvas

    @staticmethod
    def alpha_blend(
        frame: np.ndarray, sprite_bgra: np.ndarray, top_left: Tuple[int, int]
    ) -> None:
        """
        Lab 8 Alpha Blending: composite 4-channel BGRA sprite onto BGR frame
        in-place with boundary clipping.
        """
        fh, fw = frame.shape[:2]
        sh, sw = sprite_bgra.shape[:2]
        x1, y1 = top_left
        x2, y2 = x1 + sw, y1 + sh

        # Clip to frame boundaries
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(fw, x2), min(fh, y2)
        if cx1 >= cx2 or cy1 >= cy2:
            return

        sx1, sy1 = cx1 - x1, cy1 - y1
        sx2, sy2 = sx1 + (cx2 - cx1), sy1 + (cy2 - cy1)

        roi = frame[cy1:cy2, cx1:cx2]
        sprite_crop = sprite_bgra[sy1:sy2, sx1:sx2]

        alpha = sprite_crop[:, :, 3:4].astype(np.float32) / 255.0
        fg = sprite_crop[:, :, :3].astype(np.float32)
        bg = roi.astype(np.float32)

        blended = alpha * fg + (1.0 - alpha) * bg
        roi[:] = blended.astype(np.uint8)

    def render(
        self,
        frame: np.ndarray,
        tracks: List[TrackedObject],
        snapshot: BattleSnapshot,
        fps: float,
        backend_name: str,
    ) -> np.ndarray:
        """Render all bounding boxes, alpha-blended monsters, HP bars, animations, and HUD."""
        out = frame.copy()
        h, w = out.shape[:2]

        # Center arena divider line
        split_x = int(w * config.PLAYER_SPLIT_RATIO)
        cv2.line(out, (split_x, 70), (split_x, h - 65), (120, 120, 140), 1, cv2.LINE_AA)

        # Draw each tracked object and its overlaid monster
        for track in tracks:
            self._draw_tracked_monster(out, track, snapshot)

        # Draw attack / guard / heal animation
        if snapshot.animation is not None:
            self._draw_animation(out, snapshot.animation, snapshot.p1, snapshot.p2)

        # Draw top HUD & bottom status bar
        self._draw_hud(out, snapshot, fps, backend_name)
        return out

    def _draw_tracked_monster(
        self, frame: np.ndarray, track: TrackedObject, snapshot: BattleSnapshot
    ) -> None:
        x1, y1, x2, y2 = track.bbox
        p_color = (255, 190, 60) if track.player_id == 1 else (90, 110, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), p_color, 2)

        # Bobbing offset for lively idle animation
        bob = int(math.sin(cv2.getTickCount() / cv2.getTickFrequency() * 4.0 + track.track_id) * 6)
        sprite = self._get_sprite(track.class_name, track.is_rare, track.is_evolved)
        sprite_size = max(130, min(220, int(max(x2 - x1, (y2 - y1) * 0.70) * 1.15)))
        sprite_resized = cv2.resize(sprite, (sprite_size, sprite_size), interpolation=cv2.INTER_LANCZOS4)

        # Soft dark shadow behind sprite so it stands out against bright backgrounds
        shadow = np.zeros_like(sprite_resized)
        shadow[:, :, 3] = (sprite_resized[:, :, 3].astype(np.float32) * 0.55).astype(np.uint8)

        sx = int((x1 + x2) * 0.5 - sprite_size * 0.5)
        sy = max(64, y1 - int(sprite_size * 0.72) + bob)
        self.alpha_blend(frame, shadow, (sx + 4, sy + 6))
        self.alpha_blend(frame, sprite_resized, (sx, sy))

        # Label & badges
        badges = [f"P{track.player_id} #{track.track_id} {track.class_name}"]
        if track.is_rare:
            badges.append("SHINY")
        if track.is_evolved:
            badges.append("EVOLVED")
        label = " | ".join(badges)
        cv2.putText(
            frame, label, (x1, max(22, y2 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, p_color, 2
        )

        # Draw HP bar if this track is the active P1 or P2 monster
        monster: Optional[MonsterInstance] = None
        if snapshot.p1 and snapshot.p1.track_id == track.track_id:
            monster = snapshot.p1
        elif snapshot.p2 and snapshot.p2.track_id == track.track_id:
            monster = snapshot.p2

        if monster is not None:
            self._draw_hp_bar(frame, monster, (sx, max(58, sy - 22)), sprite_size)

    @staticmethod
    def _draw_hp_bar(
        frame: np.ndarray, monster: MonsterInstance, pos: Tuple[int, int], width: int
    ) -> None:
        x, y = pos
        bar_w = max(110, width)
        bar_h = 14
        ratio = max(0.0, min(1.0, monster.hp / max(1, monster.max_hp)))

        if ratio > 0.5:
            fill_color = (70, 220, 80)
        elif ratio > 0.25:
            fill_color = (40, 200, 245)
        else:
            fill_color = (50, 60, 240)

        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (30, 30, 35), -1)
        cv2.rectangle(
            frame, (x, y), (x + int(bar_w * ratio), y + bar_h), fill_color, -1
        )
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (230, 230, 230), 1)

        guard_txt = " [GUARD]" if monster.is_guarding else ""
        title = f"{monster.display_name} {monster.hp}/{monster.max_hp}{guard_txt}"
        cv2.putText(
            frame, title, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
        )

    @staticmethod
    def _draw_animation(
        frame: np.ndarray,
        anim: AnimationState,
        p1: Optional[MonsterInstance],
        p2: Optional[MonsterInstance],
    ) -> None:
        attacker = p1 if anim.attacker_player_id == 1 else p2
        defender = p1 if anim.defender_player_id == 1 else p2
        if attacker is None or defender is None:
            return

        ax = int((attacker.bbox[0] + attacker.bbox[2]) * 0.5)
        ay = int(attacker.bbox[1])
        dx = int((defender.bbox[0] + defender.bbox[2]) * 0.5)
        dy = int(defender.bbox[1])

        if anim.action_type == "attack":
            px = int(ax + (dx - ax) * anim.progress)
            py = int(ay + (dy - ay) * anim.progress - math.sin(anim.progress * math.pi) * 60)
            cv2.circle(frame, (px, py), 18, (40, 180, 255), -1)
            cv2.circle(frame, (px, py), 24, (255, 255, 255), 2)
            if anim.progress > 0.75:
                cv2.putText(
                    frame,
                    f"-{anim.value}!",
                    (dx - 25, dy - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (40, 60, 255),
                    3,
                )
        elif anim.action_type == "heal":
            cv2.circle(frame, (ax, ay), int(25 + anim.progress * 35), (80, 240, 120), 3)
            cv2.putText(
                frame,
                f"+{anim.value} HP",
                (ax - 35, ay - 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (90, 255, 130),
                2,
            )
        elif anim.action_type == "guard":
            cv2.circle(frame, (ax, ay + 30), 55, (255, 210, 80), 3)

    @staticmethod
    def _draw_hud(
        frame: np.ndarray, snapshot: BattleSnapshot, fps: float, backend_name: str
    ) -> None:
        h, w = frame.shape[:2]
        # Top banner
        cv2.rectangle(frame, (0, 0), (w, 56), (22, 24, 32), -1)
        cv2.putText(
            frame,
            f"MONSTER BATTLE  |  State: {snapshot.state}",
            (16, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 240, 255),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {fps:5.1f} | Detector: {backend_name}",
            (w - 340, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (140, 230, 180),
            1,
        )
        cv2.putText(
            frame,
            snapshot.status_message,
            (16, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (110, 220, 255),
            1,
        )

        # Bottom controls bar
        cv2.rectangle(frame, (0, h - 42), (w, h), (22, 24, 32), -1)
        controls = "[1] Attack   [2] Guard   [3] Heal   |   [M] Mock/Cam   [C] Cycle Mock   [E] Evo Demo   [R] Reset   [Q] Quit"
        cv2.putText(
            frame, controls, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 215, 225), 1
        )
