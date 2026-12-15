"""
config.py - Shared Configuration & Data Contracts for "Monster Battle"
======================================================================
Centralizes all game constants, allowed COCO classes, monster base stats,
screen dimensions, tracking thresholds, and asset/data paths so all 10
student modules share a single source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Directory & File Paths
# ---------------------------------------------------------------------------
BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR: str = os.path.join(BASE_DIR, "assets", "monsters")
MODELS_DIR: str = os.path.join(BASE_DIR, "models")
DATA_DIR: str = os.path.join(BASE_DIR, "data")
DOCS_DIR: str = os.path.join(BASE_DIR, "docs")

COCO_LABELS_PATH: str = os.path.join(BASE_DIR, "coco_labels.txt")
POKEDEX_JSON_PATH: str = os.path.join(DATA_DIR, "pokedex.json")
POKEDEX_CSV_PATH: str = os.path.join(DATA_DIR, "pokedex.csv")
GROUND_TRUTH_CSV_PATH: str = os.path.join(DATA_DIR, "ground_truth.csv")

# Optional OpenCV DNN model paths (if placed in models/, p01 loads them automatically)
YOLO_ONNX_PATH: str = os.path.join(MODELS_DIR, "yolov5s.onnx")
SSD_PROTOTXT_PATH: str = os.path.join(MODELS_DIR, "MobileNetSSD_deploy.prototxt")
SSD_CAFFEMODEL_PATH: str = os.path.join(MODELS_DIR, "MobileNetSSD_deploy.caffemodel")

# ---------------------------------------------------------------------------
# Display & Camera Settings
# ---------------------------------------------------------------------------
FRAME_WIDTH: int = 1280
FRAME_HEIGHT: int = 720
CAMERA_INDEX: int = 0
WINDOW_TITLE: str = "Monster Battle - Real-Time CV Capstone"

# ---------------------------------------------------------------------------
# Allowed COCO Classes & Detection Thresholds (Lab 5)
# ---------------------------------------------------------------------------
ALLOWED_CLASSES: Tuple[str, ...] = (
    "cup",
    "bottle",
    "book",
    "banana",
    "cell phone",
    "apple",
)

# Classes that might briefly be confused with an allowed class; used for smoothing context
CONFUSABLE_CLASSES: Dict[str, str] = {
    "wine glass": "cup",
    "bowl": "cup",
    "vase": "bottle",
    "orange": "apple",
}

DETECTION_CONF_THRESHOLD: float = 0.35
NMS_IOU_THRESHOLD: float = 0.45
LABEL_SMOOTH_WINDOW: int = 7  # Frames in temporal label smoothing buffer

# ---------------------------------------------------------------------------
# Multi-Object Tracking Settings (p02_object_tracker)
# ---------------------------------------------------------------------------
MAX_MISSED_FRAMES: int = 12       # Frames an object survives without detection
MAX_CENTROID_DIST: float = 160.0  # Max pixel distance for centroid matching
MIN_MATCH_IOU: float = 0.15       # Minimum IoU fallback for matching
PLAYER_SPLIT_RATIO: float = 0.50  # Left half (<0.5*W) = Player 1, Right = Player 2

# ---------------------------------------------------------------------------
# Rare / Shiny Classification Settings (p08_rare_monsters - Lab 4)
# ---------------------------------------------------------------------------
RARE_VOTE_WINDOW: int = 9         # Temporal majority-voting window
RARE_MIN_VOTES: int = 5           # Minimum rare votes in window to confirm shiny
RARE_SATURATION_THRESH: int = 145 # Mean HSV saturation threshold for vibrant/shiny objects
RARE_GOLD_HUE_RANGE: Tuple[int, int] = (15, 35)   # Gold/Yellow hue in OpenCV [0..179]
RARE_CYAN_HUE_RANGE: Tuple[int, int] = (85, 110)  # Neon Cyan hue in OpenCV [0..179]
RARE_STAT_MULTIPLIER: float = 1.15

# ---------------------------------------------------------------------------
# Evolution Settings (p06_evolution)
# ---------------------------------------------------------------------------
EVOLUTION_PROXIMITY_PX: float = 185.0  # Max center-to-center distance for same-player fusion
EVOLUTION_STAT_MULTIPLIER: float = 1.35
EVOLUTION_HOLD_FRAMES: int = 6         # Consecutive frames objects must stay close to fuse

# ---------------------------------------------------------------------------
# Game State Machine & Combat Constants (p03_game_rules)
# ---------------------------------------------------------------------------
STATE_WAITING_FOR_PLAYERS: str = "WAITING_FOR_PLAYERS"
STATE_PLAYER_1_TURN: str = "PLAYER_1_TURN"
STATE_ANIMATING_ATTACK: str = "ANIMATING_ATTACK"
STATE_PLAYER_2_TURN: str = "PLAYER_2_TURN"
STATE_GAME_OVER: str = "GAME_OVER"

ATTACK_ANIMATION_DURATION: float = 0.75  # Seconds for projectile/hit animation
GUARD_DAMAGE_REDUCTION: float = 0.55     # 55% damage blocked when guarding
HEAL_FRACTION_OF_MAX_HP: float = 0.24    # Heal restores 24% of max HP
CRIT_CHANCE: float = 0.12                # 12% critical hit chance
CRIT_MULTIPLIER: float = 1.45

# ---------------------------------------------------------------------------
# Monster Roster & Balanced Base Stats (p04_battle_balance)
# ---------------------------------------------------------------------------
# Tuned and verified via 1,000-battle Monte Carlo simulation so no monster > 70% win rate.
MONSTER_STATS: Dict[str, Dict[str, object]] = {
    "cup": {
        "name": "HydroDragon",
        "element": "Water",
        "max_hp": 110,
        "attack": 22,
        "defense": 10,
        "speed": 14,
        "color_bgr": (235, 160, 40),   # Vivid cerulean blue
        "accent_bgr": (255, 225, 130),
        "evolved_name": "TsunamiDragon",
    },
    "bottle": {
        "name": "FrostSerpent",
        "element": "Ice",
        "max_hp": 124,
        "attack": 19,
        "defense": 13,
        "speed": 10,
        "color_bgr": (210, 200, 60),   # Frost teal
        "accent_bgr": (255, 250, 200),
        "evolved_name": "GlacierLeviathan",
    },
    "book": {
        "name": "ArcanePegasus",
        "element": "Arcane",
        "max_hp": 104,
        "attack": 24,
        "defense": 9,
        "speed": 15,
        "color_bgr": (200, 75, 165),   # Mystic violet
        "accent_bgr": (250, 190, 240),
        "evolved_name": "CelestialPegasus",
    },
    "banana": {
        "name": "VoltWyvern",
        "element": "Electric",
        "max_hp": 98,
        "attack": 25,
        "defense": 8,
        "speed": 19,
        "color_bgr": (40, 220, 245),   # Electric yellow
        "accent_bgr": (180, 255, 255),
        "evolved_name": "ThunderWyvern",
    },
    "cell phone": {
        "name": "CyberDragon",
        "element": "Tech",
        "max_hp": 106,
        "attack": 23,
        "defense": 11,
        "speed": 17,
        "color_bgr": (130, 230, 80),   # Matrix green
        "accent_bgr": (210, 255, 190),
        "evolved_name": "QuantumDragon",
    },
    "apple": {
        "name": "InfernoDragon",
        "element": "Fire",
        "max_hp": 114,
        "attack": 21,
        "defense": 11,
        "speed": 13,
        "color_bgr": (55, 65, 235),    # Crimson red
        "accent_bgr": (140, 175, 255),
        "evolved_name": "SolarDragon",
    },
}

# Element advantage table: (attacker_element, defender_element) -> multiplier
ELEMENT_ADVANTAGE: Dict[Tuple[str, str], float] = {
    ("Water", "Fire"): 1.20,
    ("Fire", "Ice"): 1.20,
    ("Ice", "Electric"): 1.20,
    ("Electric", "Water"): 1.20,
    ("Arcane", "Tech"): 1.20,
    ("Tech", "Arcane"): 1.15,
}

# ---------------------------------------------------------------------------
# Shared Data Contracts (Dataclasses used across modules)
# ---------------------------------------------------------------------------
BBox = Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass
class Detection:
    """Output contract of p01_object_finder."""
    class_name: str
    confidence: float
    bbox: BBox


@dataclass
class TrackedObject:
    """Output contract of p02_object_tracker."""
    track_id: int
    player_id: int  # 1 (Left) or 2 (Right)
    class_name: str
    confidence: float
    bbox: BBox
    centroid: Tuple[float, float]
    missed_count: int = 0
    is_rare: bool = False
    is_evolved: bool = False
    fused_from: List[str] = field(default_factory=list)


@dataclass
class MonsterInstance:
    """Active battle monster state managed by p03_game_rules."""
    player_id: int
    species_key: str
    display_name: str
    element: str
    max_hp: int
    hp: int
    attack: int
    defense: int
    speed: int
    is_rare: bool = False
    is_evolved: bool = False
    is_guarding: bool = False
    track_id: int = -1
    bbox: BBox = (0, 0, 0, 0)
