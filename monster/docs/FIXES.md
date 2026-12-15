# Regression fixes

Run from the monster folder:

    python -m pip install -r requirements.txt
    python main.py
    python main.py --mock
    python test_monster.py .

The independent audit passed 32/32 checks after changes (22/32 before).
The real-photo checks use one scikit-image coffee cup image and two transformed
versions, not a representative six-class camera dataset. No webcam was available.
The built-in p09 evaluation is a synthetic tracking/stability check, not measured YOLO accuracy.

Changes:
- YOLO: aspect-preserving letterbox and coordinate mapping, gamma correction on very dark frames.
- Label smoothing: spatial track IDs rather than detection-list indices.
- Tracking: allow near matches across the divider without duplicating a track; preserve ownership from initial assignment. Ambiguous occlusion and fast motion remain limitations.
- Game rules: require both current detections to start or accept turn inputs; preserve current HP ratio when species/variant changes, never revive a defeated monster; finish an already-started action even if objects disappear.
- Evolution and rarity: do not create upgrades from stale detections; clear rarity votes on species changes.
- Main loop: reset classifier and fusion histories on mode/reset changes.

Battle stats and elemental advantages are unchanged. They satisfy the original
aggregate <=70% target in the seeded 1,000-battle simulation, but pairwise
matchups are still uneven. Team approval and a separate balance target are
recommended before changing gameplay design. Live-camera validation remains necessary.
