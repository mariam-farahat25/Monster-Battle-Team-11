"""
main.py - Monster Battle Live Camera Loop & Module Orchestrator
=================================================================
Orchestrates all 10 modules in real time:
  - p01_object_finder   : Object detection + temporal label smoothing
  - p02_object_tracker  : Persistent Player 1 / Player 2 tracking
  - p08_rare_monsters   : Shiny/rare ROI sub-classification
  - p06_evolution       : Same-player proximity fusion
  - p03_game_rules      : Turn-based battle state machine
  - p05_monster_artist  : RGBA alpha-blending & HUD rendering
  - p07_collection      : Persistent JSON/CSV Pokédex

Usage:
    python main.py          # Auto-opens webcam (or falls back to Mock mode)
    python main.py --mock   # Starts directly in Mock Demo mode
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

import config
from modules.p01_object_finder import ObjectFinder
from modules.p02_object_tracker import ObjectTracker
from modules.p03_game_rules import GameRulesEngine
from modules.p05_monster_artist import MonsterArtist
from modules.p06_evolution import EvolutionDetector
from modules.p07_collection import PokedexCollection
from modules.p08_rare_monsters import RareMonsterClassifier


def create_mock_desk_frame(width: int, height: int) -> np.ndarray:
    """Create a clean dark-wood desk backdrop for Mock mode."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (42, 36, 32)
    cv2.rectangle(frame, (24, 70), (width - 24, height - 55), (56, 48, 42), -1)
    cv2.putText(
        frame,
        "MOCK DESK ARENA (Press [M] to toggle Webcam)",
        (width // 2 - 210, height - 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (140, 140, 150),
        1,
    )
    return frame


def open_camera(index: int | None = None) -> cv2.VideoCapture | None:
    """Try available cameras/backends and verify that a real frame can be read."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for idx in ([index] if index is not None else [0, 1, 2]):
        for backend in backends:
            cap = None
            keep = False
            try:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    continue
                for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH),
                                    (cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)):
                    cap.set(prop, value)
                for _ in range(8):
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        print(f"Camera {idx} opened (backend {backend})", flush=True)
                        keep = True
                        return cap
                    time.sleep(.08)
            except cv2.error as exc:
                print(f"Camera {idx}, backend {backend}: {exc}", flush=True)
            finally:
                if cap is not None and not keep:
                    cap.release()
    return None


def run_game(start_mock: bool = False, camera_index: int | None = None,
             require_camera: bool = False, max_frames: int = 0) -> None:
    """Main real-time OpenCV game loop."""
    cap = None if start_mock else open_camera(camera_index)
    use_mock = start_mock or cap is None
    if use_mock and not start_mock:
        if require_camera:
            raise RuntimeError("No readable webcam. Enable camera access in Windows Settings > Privacy & security > Camera; close other camera apps and retry.")
        print("[INFO] No readable webcam; starting Mock Demo mode (M retries camera).", flush=True)

    finder = ObjectFinder(use_mock=use_mock)
    tracker = ObjectTracker()
    rare_clf = RareMonsterClassifier()
    evo_detector = EvolutionDetector()
    rules = GameRulesEngine()
    artist = MonsterArtist()
    pokedex = PokedexCollection()

    win_recorded = False
    prev_t = time.perf_counter()
    fps = 0.0

    rendered_count = 0
    try:
        while True:
            now_t = time.perf_counter()
            dt = max(1e-6, now_t - prev_t)
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_t = now_t

            frame_valid = True
            if finder.use_mock:
                frame = create_mock_desk_frame(config.FRAME_WIDTH, config.FRAME_HEIGHT)
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok or frame is None:
                    frame_valid = False
                    frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(frame, "Camera frame unavailable - press M for mock", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
                else:
                    frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

            # 1. Detect & smooth labels
            detections = finder.detect(frame) if frame_valid else []

            # 2. Track persistent IDs across frames
            tracks = tracker.update(detections, frame_width=frame.shape[1])

            # 3. Classify rare/shiny variants
            tracks = rare_clf.classify(frame, tracks)

            # 4. Check same-player proximity evolution
            tracks = evo_detector.process(tracks)

            # 5. Record newly discovered monsters to Pokédex
            if not finder.use_mock:
                pokedex.record_tracks([t for t in tracks if t.missed_count == 0])

            # 6. Advance battle state machine
            snapshot = rules.update(tracks, now=now_t)
            if (
                snapshot.state == config.STATE_GAME_OVER
                and snapshot.winner_player_id is not None
                and not win_recorded
            ):
                winner = (
                    snapshot.p1 if snapshot.winner_player_id == 1 else snapshot.p2
                )
                if winner is not None and not finder.use_mock:
                    pokedex.record_win(winner)
                win_recorded = True

            # 7. Render alpha-blended monsters, HP bars, animations & HUD
            rendered = artist.render(frame, tracks, snapshot, fps, finder.backend)
            cv2.imshow(config.WINDOW_TITLE, rendered)

            # 8. Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            rendered_count += 1
            if max_frames and rendered_count >= max_frames:
                print(f"Rendered {rendered_count} frames successfully ({finder.backend})", flush=True)
                break
            if cv2.getWindowProperty(config.WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("q"), 27):  # 'q' or ESC
                break
            elif key in (ord("1"), ord("2"), ord("3")):
                rules.handle_action(chr(key), now=now_t)
            elif key == ord("r"):
                rules.reset()
                tracker.reset()
                finder.smoother.reset()
                rare_clf.reset()
                evo_detector.reset()
                win_recorded = False
            elif key == ord("m"):
                if finder.use_mock:
                    if cap is None or not cap.isOpened():
                        cap = open_camera(camera_index)
                    if cap is not None and cap.isOpened():
                        finder.set_mock_mode(False)
                        tracker.reset()
                        rare_clf.reset()
                        evo_detector.reset()
                        rules.reset()
                        win_recorded = False
                else:
                    finder.set_mock_mode(True)
                    if cap is not None:
                        cap.release()
                        cap = None
                    tracker.reset()
                    rare_clf.reset()
                    evo_detector.reset()
                    rules.reset()
                    win_recorded = False
            elif key == ord("c") and finder.use_mock:
                finder.cycle_mock_objects()
                tracker.reset()
                rare_clf.reset()
                evo_detector.reset()
                rules.reset()
                win_recorded = False
            elif key == ord("e") and finder.use_mock:
                finder.toggle_mock_evolution_object()
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Monster Battle - Real-Time CV Game")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Start directly in Mock Demo mode without opening a webcam",
    )
    parser.add_argument("--camera", type=int, default=None, help="Camera index; default auto-detects 0, 1, 2")
    parser.add_argument("--require-camera", action="store_true", help="Report camera failure instead of mock fallback")
    parser.add_argument("--frames", type=int, default=0, help="Exit after N rendered frames (smoke test)")
    args = parser.parse_args()
    run_game(start_mock=args.mock, camera_index=args.camera, require_camera=args.require_camera, max_frames=args.frames)


if __name__ == "__main__":
    main()
