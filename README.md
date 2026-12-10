# Badminton Match Analytics & Broadcast HUD Overlay

An automated computer vision and telemetry pipeline for recorded broadcast-style (spider-cam) badminton footage. Built to support both **Singles** (`P1`–`P2`) and **Doubles** (`P1`–`P4` across Men's, Women's, and Mixed matches), this system maps pixel coordinates onto a standard BWF 2D court plane to compute shuttle speeds, player movement distances, shot counts, shot classifications, and a broadcast HUD with a live 2D tactical court map.

---

## Visual Preview

### Court Calibration Check
![Court Calibration Check](docs/assets/calib_check.png)

### Final HUD Output
![Final HUD Output](docs/assets/final_hud.png)

---

## Key Features

* **BWF Court Calibration (Homography):** Maps broadcast camera perspective onto standard BWF court dimensions ($13.4\text{ m} \times 6.1\text{ m}$ for doubles; $13.4\text{ m} \times 5.18\text{ m}$ for singles) using a 6-point planar homography.
* **Rally & Game/Set Segmentation:** Detects active play intervals inside the calibrated court polygon and tracks game/set boundaries (`game_reset`) to manage cumulative distance resets.
* **GPU-Accelerated Player & Shuttle Tracking:** Uses `ultralytics` YOLOv8 (`models/detectors/yolov8n.pt`) with CUDA acceleration to track player foot-contact positions (`P1`–`P4` in `DOUBLES`; `P1`–`P2` in `SINGLES`) and extract shuttlecock trajectories across rally frames.
* **Side-Locked Track Stabilization & Gap Interpolation:** Keeps near-side (`P1`, `P3`) and far-side (`P2`, `P4`) player IDs from swapping across the net and interpolates short missing detection gaps so players stay visible on the 2D court map.
* **Dual Distance Telemetry:**
  * **Active Rally Distance ($\text{m}$):** Accumulates player displacement during an active rally and resets to `0.0 m` between rallies.
  * **Game/Set Cumulative Distance ($\text{m}$):** Aggregates player distance across rallies within a game/set and resets when a new game/set starts.
* **Contact-Based Shot & Speed Engine:** Detects racket-to-shuttle impacts using player proximity, shuttle presence, velocity rebounds, and minimum swing intervals (`--min-shot-gap`), reporting **Latest Shot Speed ($\text{km/h}$)**, **Peak Rally Speed ($\text{km/h}$)**, **Shot Count**, and **Shot Classifications** (`Serve`, `Smash`, `Clear`, `Drop`, `Drive`, `Lift`, `Net Shot`).
* **Broadcast HUD & 2D Court Map Renderer:** Composites translucent dark cards—top-left stacked rally & shot summary (`PT`, `No of Shots`, `Type of Shot`), split top-right `LATEST SPEED` and `PEAK SPEED` cards, compact bottom-left `DISTANCE COVERED` card with player color indicators, and bottom-right 2D `COURT MAP`—onto the source video.

---

## Project Structure

```text
Badminton_HUD_Analytics/
├── data/
│   ├── raw/                        # Input match videos (e.g., dataset_1.mp4)
│   ├── calibrations/               # Saved court homography JSON files
│   ├── rally_plans/                # Rally frame windows & game reset plans
│   ├── telemetry/                  # Extracted tracking & shot event JSON files
│   └── outputs/                    # Calibration checks & final rendered HUD videos
├── docs/
│   └── TECHNICAL_GUIDE.md          # Detailed mathematical formulas, methods & step-by-step guide
├── models/
│   ├── detectors/                  # Detector weights (e.g., yolov8n.pt)
├── scripts/
│   ├── analyze_shots.py            # Runner script for shot, speed & distance analysis
│   ├── calibrate.py                # Quick entry point for court calibration
│   └── track.py                    # Quick entry point for player & shuttle tracking
├── src/
│   ├── analytics/
│   │   └── shot_engine.py          # Side-locked player stabilization, shuttle interpolation, speed, shots & typing
│   ├── cli/
│   │   ├── calibrate_court.py      # Phase 1: court keypoints, homography & Singles/Doubles check
│   │   ├── plan_rallies.py         # Phase 1: auto-detect rallies + game/set markers
│   │   ├── review_plan.py          # Phase 1: quick CLI/visual check & edit of rally boundaries
│   │   ├── track_objects.py        # Phase 2: player & shuttle tracking
│   │   ├── analyze_events.py       # Phase 3: shot detection, speed (km/h), distance & point time
│   │   └── render_hud.py           # Phase 4: 2D court map + HUD video compositor
│   ├── geometry/
│   │   ├── court_model.py          # BWF standard dimensions
│   │   └── homography.py           # Pixel <-> Court meter transformations
│   ├── rallies/
│   │   ├── detector.py             # Court-masked motion activity rally detector
│   │   └── schema.py               # Rally JSON schema & validation
│   ├── rendering/
│   │   ├── court_map.py            # Top-down 2D BWF court map generator
│   │   └── hud_renderer.py         # Full frame HUD compositing
│   └── tracking/
│       └── player_tracker.py       # Foot-point projection, ID assignment & distance math
├── tools/
│   └── verify_calibration.py       # Visual overlay check for court homography
├── render.py                       # Quick entry point to render final HUD video
├── run_all.py                      # End-to-end runner across calibration, tracking, shots & HUD render
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Environment & Hardware Requirements

* **OS:** Windows 10/11 (or Linux)
* **Python:** 3.10+ (tested on Python 3.14.2)
* **GPU:** NVIDIA GPU with CUDA support (tested on NVIDIA RTX 4060 Laptop GPU)
* **Core Libraries:** `ultralytics`, `torch` (CUDA), `opencv-python`, `numpy`

### Installation

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Install the CUDA-enabled PyTorch build matching your local CUDA driver if not already installed.)*

---

## Quick Start Pipeline

Run each stage sequentially from the project root with `venv` activated:

### 1. Calibrate the Court (6-Point Homography)
```powershell
python -m src.cli.calibrate_court --video data/raw/dataset_1.mp4 --frame 0 --mode DOUBLES
python -m tools.verify_calibration --calib data/calibrations/dataset_1_calib.json
```
*Click the 4 outer court corners and 2 net-line sideline intersections (`0 0`, `0 6.1`, `13.4 6.1`, `13.4 0`, `6.7 0`, `6.7 6.1`), press `s` to save, and inspect `data/outputs/phase1_calib_check.png`.*

### 2. Plan & Review Rally Windows
```powershell
python -m src.cli.plan_rallies --video data/raw/dataset_1.mp4 --calib data/calibrations/dataset_1_calib.json
python -m src.cli.review_plan --plan data/rally_plans/dataset_1_rallies.json
```
*Inspect or merge rally intervals, configure `game_reset` flags for new games/sets, and type `save`.*

### 3. Track Players & Shuttle Trajectory
```powershell
python -m src.cli.track_objects --video data/raw/dataset_1.mp4 --calib data/calibrations/dataset_1_calib.json --plan data/rally_plans/dataset_1_rallies.json
```

### 4. Detect Shots & Compute Shuttle Speeds
```powershell
python scripts/analyze_shots.py
```

### 5. Render Final HUD Video
```powershell
python render.py
```

For full mathematical derivations, thresholds, and design notes, see [`docs/TECHNICAL_GUIDE.md`](docs/TECHNICAL_GUIDE.md).