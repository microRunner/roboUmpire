<p align="center">
  <img src="assets/logo.png" alt="roboUmpire logo" width="260" />
</p>

<h1 align="center">roboUmpire</h1>

<p align="center">
  <strong>Single-camera AI DRS &amp; LBW ball-tracking engine for indoor cricket.</strong><br/>
  Monocular 3D Hawk-Eye trajectory projection · Acoustic UltraEdge (bat vs. pad) · Law 36 LBW verdict · Slow-mo broadcast replays.<br/><br/>
  <strong>Live Web App (Cloud Run):</strong> <a href="https://roboumpire-746450216411.us-central1.run.app">https://roboumpire-746450216411.us-central1.run.app</a>
</p>

---

## Demo & Sample Outputs

### Slow-Motion Hawk-Eye & DRS Replays (0.25×)

<table>
  <tr>
    <td align="center">
      <strong>LBW: OUT (Three Reds)</strong><br/>
      <img src="assets/demo_lbw_out.gif" alt="LBW OUT slow-motion DRS replay" width="320" /><br/>
      <sub>No Bat (Pad) · Pitching In Line · Impact In Line · Wickets Hitting (<a href="assets/demo_lbw_out.mp4">full MP4</a>)</sub>
    </td>
    <td align="center">
      <strong>Close Call — NOT OUT (Umpire's Call)</strong><br/>
      <img src="assets/demo_close_not_out.gif" alt="Close call NOT OUT slow-motion DRS replay" width="320" /><br/>
      <sub>Missed bat, hit pad · Clipping leg stump (Umpire's Call), saved by pitching outside leg</sub>
    </td>
  </tr>
</table>

### Diagnostic Summaries (Camera View + Side View + Top-Down Pitch Map)

#### 1. LBW: OUT — Three Reds (`28.7 km/h`, `4.3 px` fit error)
![LBW OUT summary](assets/demo_lbw_out.png)

#### 2. Close Call — Missed Bat, Hit Pad, NOT OUT (`29.3 km/h`, Umpire's Call clipping by 2.8 cm)
![Close call NOT OUT summary](assets/demo_close_not_out.png)

#### 3. Saved by UltraEdge — Bat Hit Overrides Three Reds (`27.1 km/h`, `4.2 px` fit error)
![Bat hit saved by UltraEdge summary](assets/demo_bat_saved.png)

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

### Or run the local Web UI (same UI as Cloud Run, 100% offline)
```bash
PYTHONPATH=src .venv/bin/uvicorn web:app --host 0.0.0.0 --port 8080
```
Then open **http://localhost:8080** in Chrome (uploads and replays are saved locally in `local_jobs/`).

---

## Cloud Run Deployment

The web uploader ([`src/web.py`](src/web.py)) is deployed on Google Cloud Run (`roboumpire-app-2026`, `us-central1`) with **Google Sign-In**, per-user private GCS isolation (`users/{uid}/jobs/{job_id}/`), direct-to-GCS signed URL uploads, and 14-day automatic cleanup:

- **Live URL**: https://roboumpire-746450216411.us-central1.run.app

### Required Cloud Run environment variables
- `BUCKET_NAME` — GCS bucket for uploads & replays
- `GOOGLE_CLIENT_ID` — OAuth 2.0 Web Client ID (Authorized JavaScript origin: `https://roboumpire-746450216411.us-central1.run.app`)
- `SESSION_SECRET` — Random 32-byte hex secret for signing `HttpOnly` session cookies (`openssl rand -hex 32`)
- `ROBOUMPIRE_ALLOWED_EMAILS` *(optional)* — Comma-separated email allowlist (omit to allow any Google account with private per-user replays)

To redeploy after local changes:
```bash
gcloud run deploy roboumpire \
  --source . \
  --project roboumpire-app-2026 \
  --region us-central1 \
  --update-env-vars "GOOGLE_CLIENT_ID=YOUR_CLIENT_ID.apps.googleusercontent.com,SESSION_SECRET=$(openssl rand -hex 32)"
```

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
│   ├── web.py               # FastAPI mobile uploader & Cloud Run replay server
│   ├── validate_accuracy.py # Holdout trajectory prediction benchmark
│   └── run_pipeline.py      # End-to-end CLI entrypoint
├── Dockerfile               # Cloud Run container (Python 3.11 + ffmpeg)
├── .dockerignore
├── DESIGN.md                # Full technical design & math documentation
├── requirements.txt
└── README.md
```

See [DESIGN.md](DESIGN.md) for the complete mathematical formulation, calibration equations, and Phase 2 mobile app roadmap.
