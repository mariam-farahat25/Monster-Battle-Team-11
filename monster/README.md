# Monster Battle — Team 11

A real-time, camera-based two-player monster battle game. The system detects supported everyday objects with a pretrained YOLOv5s ONNX model, tracks objects on the two player sides, maps them to monsters, and runs turn-based battles.

## Requirements

- Python 3.11 or 3.12 is recommended for the Windows setup described in `START_HERE_AR.txt`.
- Python 3.13.5 was also used successfully for the independent test run packaged with this handoff.
- A webcam is required for live play and the live camera accuracy test.
- Windows users can use `START_MONSTER.bat`; alternatively, use the commands below from this folder.

## Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Main dependencies:
- NumPy (`>=1.26,<3`)
- OpenCV-Python (`>=4.10,<5`)
- scikit-image

The ONNX model is already included at `models/yolov5s.onnx`; model training is not required to run the project.

## Run the program

Start the interactive launcher:

```bash
python launcher.py
```

Or start the game directly:

```bash
python main.py
```

For a demo without a webcam:

```bash
python main.py --mock
```

The game controls are shown in the application (Attack, Guard, Heal, Reset, Exit). In live mode, place one supported object in each player's camera half. Camera access should only be enabled after all participants have agreed.

## Run tests

Independent regression checks:

```bash
python test_monster.py .
```

Offline synthetic tracking evaluation:

```bash
python -m modules.p09_test_runner
```

Combat balance simulation:

```bash
python -m modules.p04_battle_balance
```

Live camera evaluation (requires consent and a webcam):

```bash
python live_accuracy_test.py --consent
```

The live test guides the operator through the six supported classes and a 300-sample schedule. It writes CSV/TXT results under `reports/`. A partial run is not a complete evaluation. No camera images or video are saved by this test.

## Data and evaluation files

- `data/ground_truth.csv`: 300 labelled object-position observations for the paired synthetic tracking evaluation. Columns include object ID, position ID, player side, expected class, and bounding-box coordinates (`x1,y1,x2,y2`).
- `data/pokedex.csv` and `data/pokedex.json`: game collection data.
- `docs/test_results_final.txt`: regression test output and combat balance simulation results.
- `docs/synthetic_evaluation_final.txt`: synthetic tracking metrics.

**Important evaluation note:** the 300-row ground-truth dataset and the 100% tracked accuracy reported for it are synthetic tracker-evaluation results. They are not real-world YOLO camera accuracy. The packaged final test report records 38 independent checks passing, but live webcam accuracy and Windows camera GUI behavior were not verified in the test environment. Run the consent-gated live test on the target computer and include its output if the instructor requires real-camera measurements.

## Project structure

- `main.py`, `launcher.py`: game entry points.
- `config.py`: shared configuration and data structures.
- `modules/p01_object_finder.py`: object detection and label smoothing.
- `modules/p02_object_tracker.py`: object tracking and identity continuity.
- `modules/p03_game_rules.py`: battle state and turn rules.
- `modules/p04_battle_balance.py`: monster stats, damage, and balance simulation.
- `modules/p05_monster_artist.py`: game rendering and animation.
- `modules/p06_evolution.py`: evolution detection.
- `modules/p07_collection.py`: Pokédex persistence.
- `modules/p08_rare_monsters.py`: rare-monster classification.
- `modules/p09_test_runner.py`: offline synthetic evaluation.
- `assets/`, `models/`, `data/`: sprites, pretrained model, labels, and data.
