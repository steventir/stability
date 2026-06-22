# Badminton Stability Tracker

Real-time player stability tracking and ground reaction force estimation using computer vision (MediaPipe Pose + OpenCV).

## Features

- **Pose detection** via MediaPipe Pose (33 body landmarks)
- **Stability score** (0–100%) based on centre-of-mass position within base of support
- **Ground reaction force (GRF)** estimated from body mass and dynamic CoM motion
- **Per-foot load distribution** (left / right)
- **Knee flexion angles** (left / right)
- **Trunk lean angle**
- **Airborne detection** (jump tracking)
- **Force units**: Newtons (N), kg-force (kgf), pounds-force (lbf) — switchable live with `u`

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Webcam (default)
python tracker.py

# Video file
python tracker.py --source match_clip.mp4

# Set force unit
python tracker.py --unit kgf          # kg-force
python tracker.py --unit lbf          # pounds-force
python tracker.py --unit N            # Newtons (default)

# Set athlete body mass (used for force scaling)
python tracker.py --mass 65

# Save annotated output
python tracker.py --source input.mp4 --output annotated.mp4
```

### Live keyboard controls

| Key | Action |
|-----|--------|
| `u` | Cycle force unit (N → kgf → lbf → N) |
| `q` | Quit |

## Architecture

```
stability/
├── __init__.py
├── biomechanics.py   # Force & stability maths
├── overlay.py        # OpenCV HUD drawing
└── units.py          # Unit conversion (N / kgf / lbf)
tracker.py            # Main entry point
tests/
├── test_units.py
└── test_biomechanics.py
```

## HUD Description

| Field | Description |
|-------|-------------|
| Stability | % — how centred CoM is within foot base |
| GRF (total) | Estimated ground reaction force |
| Left / Right foot | Per-foot load estimate |
| Knee flex L/R | Knee flexion degrees each side |
| Trunk lean | Torso angle from vertical |
| AIRBORNE | Yellow badge when player is in the air |
| CoM dot | Centre-of-mass position on video |

Colour coding: Green ≥ 70% stable · Yellow 40–70% · Red < 40%.

## Force Estimation Method

GRF is estimated from:
1. Static component: `body_mass × g`
2. Dynamic component: vertical CoM acceleration between frames × body mass
3. Load distribution: proportional to lateral CoM offset between the two feet
