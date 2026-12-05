<p align="center">
  <img src="assets/logo.png" alt="roboUmpire logo" width="260" />
</p>

<h1 align="center">roboUmpire</h1>

<p align="center">
  <strong>Single-camera AI DRS &amp; LBW ball-tracking engine for indoor cricket.</strong><br/>
  Monocular 3D Hawk-Eye trajectory projection · Acoustic UltraEdge (bat vs. pad) · Law 36 LBW verdict · Slow-mo broadcast replays.
</p>

---

## Features
- **Single-Camera 3D Ball Tracking**: Place one smartphone on the floor beside the bowler (60 fps portrait). Uses gravity ($g = 9.81\text{ m/s}^2$), apparent ball diameter, and automatic stump calibration to reconstruct the full 3D trajectory.
- **Automatic Delivery Detection**: Scans an entire session video and isolates every bowled delivery (filtering out walking, throw-backs, and phone pickup).
- **Acoustic UltraEdge (Snicko)**: Aligns 48 kHz video audio using the speed of sound ($Z / 343\text{ m/s}$) to separate sharp wooden-bat hits from soft pad/leg impacts — with a live waveform strip on the DRS HUD.
- **Full Law 36 LBW Engine**: Evaluates **UltraEdge**, **Pitching** (In Line / Outside Off / Outside Leg / Full Toss), **Impact**, and **Wickets** (Hitting / Umpire's Call / Missing) for both right-handed (`rhb`) and left-handed (`lhb`) batters.
- **Broadcast Replays & Zero-Overlay Viewer**: Outputs 0.25× slow-motion H.264 MP4 replays with an animated DRS reveal + Stump View inset, side/top-down diagnostic plots, and a self-contained `viewer.html` with frame-by-frame stepping.

---

## Quick Start

### 1. Install dependencies
Requires Python 3.10+ and `ffmpeg`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Run on a hallway cricket video
```bash
.venv/bin/python src/run_pipeline.py path/to/video.mp4 \
  --out output \
  --distance-ft 23 \
  --stump-in 18 \
  --batter rhb
```

### 3. Watch the replays
Open `output/viewer.html` in Chrome (or play `output/delivery_XX_hawkeye.mp4` directly).

---

## Project Structure

```
roboUmpire/
├── assets/
│   └── logo.png             # roboUmpire emblem
├── src/
│   ├── config.py            # Physical constants & camera setup
│   ├── calibrate.py         # Auto stump detection & pinhole geometry solver
│   ├── tracker.py           # FFmpeg-piped yellow ball tracker & bounce/impact detection
│   ├── audio_edge.py        # 48 kHz UltraEdge bat-vs-pad acoustic analyzer
│   ├── physics.py           # Monocular 3D parabolic fit & Law 36 LBW engine
│   ├── render.py            # Slow-mo Hawk-Eye MP4 & diagnostic PNG renderer
│   ├── make_viewer.py       # Self-contained HTML DRS replay viewer
│   ├── validate_accuracy.py # Holdout trajectory prediction benchmark
│   └── run_pipeline.py      # End-to-end CLI entrypoint
├── DESIGN.md                # Full technical design & math documentation
├── requirements.txt
└── README.md
```

See [DESIGN.md](DESIGN.md) for the complete mathematical formulation, calibration equations, and Phase 2 mobile app roadmap.
