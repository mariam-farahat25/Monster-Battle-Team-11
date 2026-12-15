# Monster Battle — One-Page Capstone Project Plan

## 1. Project
**Monster Battle** is a real-time, two-player computer vision game built with Python, OpenCV, and NumPy. Two players place everyday desk objects (`cup`, `bottle`, `book`, `banana`, `cell phone`, `apple`) in front of a live webcam. The system detects each object, spawns a unique animated monster sprite above its bounding box, tracks it smoothly as the object moves, and lets players take turns battling via keyboard (`[1] Attack`, `[2] Guard`, `[3] Heal`) until one monster's HP reaches zero.

---

## 2. Pipeline
```
[Webcam / Mock Frame]
        │
        ▼
[p01 Object Finder] ──(COCO filter + 7-frame LabelSmoother)──► Detections
        │
        ▼
[p02 Object Tracker] ─(Centroid/IoU + missed_count survival)──► TrackedObjects (P1 Left / P2 Right)
        │
        ├──► [p08 Rare Classifier] ──(HSV ROI + 9-frame majority vote)──► is_rare flag
        │
        └──► [p06 Evolution] ────────(Same-player proximity fusion)──────► is_evolved flag
                │
                ▼
[p03 Game Rules] ◄──(Keyboard: 1/2/3)──► [p04 Battle Balance] ──► BattleSnapshot
        │                                                                 │
        ▼                                                                 ▼
[p07 Pokédex JSON/CSV]                                        [p05 Monster Artist]
                                                              (RGBA Alpha Blend + HUD)
```

---

## 3. Parts & Owners (10-Student Team)
| # | Part / Responsibility | Module Filename | Owner |
|---|---|---|---|
| 1 | Object Detector & Label Smoother | `modules/p01_object_finder.py` | `[Student Name 1]` |
| 2 | Multi-Object Tracker (P1/P2 + Missed Frames) | `modules/p02_object_tracker.py` | `[Student Name 2]` |
| 3 | Turn-Based Battle State Machine | `modules/p03_game_rules.py` | `[Student Name 3]` |
| 4 | Stats & 1,000-Battle Balance Simulator | `modules/p04_battle_balance.py` | `[Student Name 4]` |
| 5 | RGBA Alpha-Blending & HUD Artist | `modules/p05_monster_artist.py` | `[Student Name 5]` |
| 6 | Proximity Fusion & Evolution Detector | `modules/p06_evolution.py` | `[Student Name 6]` |
| 7 | Persistent JSON/CSV Pokédex Tracker | `modules/p07_collection.py` | `[Student Name 7]` |
| 8 | Fine-Grained Rare/Shiny ROI Classifier | `modules/p08_rare_monsters.py` | `[Student Name 8]` |
| 9 | Offline Accuracy & Stability Test Runner | `modules/p09_test_runner.py` | `[Student Name 9]` |
| 10 | Main Loop, Config & System Integration | `main.py`, `config.py` | `[Student Name 10]` |

---

## 4. Test Plan
1. **CV Accuracy & Stability (`modules/p09_test_runner.py`):** Evaluate 15 objects across 20 positions against `data/ground_truth.csv` with injected frame drops and confusable label noise. Target: **>90% detection accuracy**, **<10% flicker rate**, and **0% cross-player ID jumps**.
2. **Game Balance (`modules/p04_battle_balance.py`):** Run **1,000 simulated Monte Carlo battles** across all 6 monster species. Pass criterion: **no monster exceeds a 70% win rate**.

---

## 5. Risks, Limits & Consent
- **Supported Classes (`coco_labels.txt`):** Limited to `cup`, `bottle`, `book`, `banana`, `cell phone`, and `apple`. Unknown or heavily occluded objects may fail detection or trigger fallback tracking up to `MAX_MISSED_FRAMES` (12 frames).
- **Lighting Sensitivity:** Harsh glare or dim lighting can shift HSV saturation/hue used by `p08_rare_monsters.py`; temporal majority voting (9 frames) mitigates brief lighting flicker.
- **Participant Consent:** All players must consent before live camera capture. No raw video frames are saved to disk; only anonymized monster stats and discovery counts are persisted in `data/pokedex.json` and `data/pokedex.csv`.

---

## 6. Smallest Working Version (Lab Milestone 1)
Place **1 supported object** (e.g., a `cup`) on the desk in front of the webcam, detect its bounding box via `p01_object_finder.py`, assign a persistent ID via `p02_object_tracker.py`, and alpha-blend its procedural RGBA monster sprite above the box via `p05_monster_artist.py` so the monster follows the object smoothly as it moves across the desk.
