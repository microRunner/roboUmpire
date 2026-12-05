# roboUmpire — System Design Document

## 1. Overview & Goal
**roboUmpire** is a single-camera, monocular 3D cricket ball-tracking and **DRS (Decision Review System)** engine built for indoor hallway cricket. Using a single smartphone placed on the floor beside the bowler (60 fps portrait video + 48 kHz audio), roboUmpire automatically:

1. **Calibrates** the 3D pitch geometry from the neon-green stumps and known physical dimensions.
2. **Detects & tracks** every bowled yellow tennis ball in 2D across all 60 fps frames.
3. **Identifies** the floor bounce point and bat/pad impact frame.
4. **Distinguishes wooden bat hits from pad/leg impacts** via speed-of-sound-aligned **UltraEdge (Snicko)** acoustic analysis.
5. **Reconstructs the 3D parabolic trajectory** and projects where the ball *would have gone* at the stumps.
6. **Evaluates Law 36 LBW** (UltraEdge, Pitching, Impact, Wickets) and renders slow-motion Hawk-Eye replays, diagnostic plots, and a zero-overlay HTML viewer.

---

## 2. Physical Setup & Coordinate System

```
World Frame (meters):
  Origin (0, 0, 0) : Directly below camera lens on the hallway floor
  +X               : Right (from bowler's perspective)
  +Y               : Up from the floor (Y = 0 is floor plane)
  +Z               : Forward down the hallway toward the stumps

Default Measurements:
  Camera-to-stumps (Z_stumps) : 23 ft  (7.0104 m)
  Stump height (H_stumps)     : 18 in  (0.4572 m)
  Ball diameter (D_ball)      : 6.7 cm (0.067 m, standard tennis ball)
  Camera lens height (h_cam)  : ~5 cm  (phone resting on floor)
```

For Law 36 lateral line checks, `X` relative to stump center is normalized by batter handedness (`RHB` vs `LHB`) so `side_x < 0` is always **OFF side** and `side_x > 0` is always **LEG side**.

---

## 3. Pipeline Architecture

```mermaid
flowchart LR
    V[60fps Video + 48kHz Audio] --> C[1. Scene Calibration]
    V --> T[2. FFmpeg Ball Tracker]
    V --> A[3. UltraEdge Audio]
    C --> T
    T --> E[4. Bounce & Impact Events]
    E --> P[5. Monocular 3D Physics Fit]
    C --> P
    A --> L[6. Law 36 LBW Engine]
    P --> L
    L --> R[7. Hawk-Eye Renderer + Viewer]
```

### Stage 1: Automatic Scene Calibration ([`src/calibrate.py`](src/calibrate.py))
- **Unobstructed Background Selection**: Samples frames across the entire video, scores each frame by visible neon-green stump pixel area, and takes a temporal median of the cleanest unobstructed frames. This handles cases where the batsman stands in front of the stumps at the start of recording.
- **Stump Bounding Box**: Segments the neon-green vertical stump poles in HSV space to obtain `(u_left, u_right, v_top, v_bottom)`.
- **Pinhole Intrinsics & Pitch Solver**: Solves camera focal length $f_{\text{px}}$ and upward tilt angle $\theta$ analytically from the exact stump top/bottom vertical pixel positions:
  $$\frac{v_{\text{bot}} - c_y}{v_{\text{top}} - c_y} = \frac{\tan(\theta + \alpha_0)}{\tan(\theta - \alpha_1)}, \quad \alpha_0 = \arctan\left(\frac{h_c}{Z_s}\right), \quad \alpha_1 = \arctan\left(\frac{H_s - h_c}{Z_s}\right)$$

### Stage 2: Fast Ball Detection & Tracking ([`src/tracker.py`](src/tracker.py))
- **Streaming Decode**: Uses a multi-threaded `ffmpeg` pipe scaled to `540×960` BGR24 for fast sequential scanning (avoiding slow single-threaded HEVC 10-bit random seeks).
- **Motion + Color Fusion**: Combines background subtraction (`|frame - bg|`), frame-to-frame differencing (`|frame[t] - frame[t-1]|`), HSV optic-yellow filtering, and BGR `(G - B)` yellow dominance so the ball remains detectable even against bright frosted glass or dark doors.
- **Motion-Blur-Invariant Radius**: Uses the minor axis of `cv2.minAreaRect` (`r_perp`) so high-speed vertical motion blur near the lens does not inflate apparent ball size.
- **Glossy Floor Reflection Rejection**: Drops lower, dimmer mirror candidates aligned vertically beneath a primary ball below the horizon.
- **Delivery Auto-Segmentation**: Keeps tracks that enter from the upper release zone (`v_start < 0.35 H`), start close (`r_perp >= 15 px`), drop rapidly, and shrink in apparent radius as they travel toward the stumps.

### Stage 3: Bounce & Impact Event Detection ([`src/tracker.py`](src/tracker.py))
- **First Floor Bounce**: Identifies the first local maximum in image $v$ near the floor (`v >= 0.78 H`) with strong downward approach ($\dot{v} > 12\text{ px/frame}$) and immediate upward reversal ($\dot{v} < -2\text{ px/frame}$).
- **Bat / Pad Impact**: Scans post-bounce frames for:
  - Sharp 1-frame horizontal/vertical deflection (`|Δdu| > 6.5` or `Δdv > 11.0 px/frame`),
  - **2-frame horizontal slope break** (`|du_f2 - du_b2| > 4.2 px/frame`) to catch softer leg/pad deflections split across two frames,
  - Sudden radius jump (`Δr > 3.5 px`, ball hit back toward bowler), or
  - Occlusion gap ($\ge 4$ missing frames).

### Stage 4: UltraEdge Acoustic Bat-vs-Pad Detection ([`src/audio_edge.py`](src/audio_edge.py))
- Extracts 48 kHz mono PCM audio from the video via `ffmpeg`.
- Aligns video impact time $t_{\text{impact}}$ to microphone arrival time using the speed of sound:
  $$t_{\text{audio}} = t_{\text{impact}} + \frac{Z_{\text{impact}}}{343\text{ m/s}}$$
- Computes high-frequency impulse energy (first-difference RMS) and peak amplitude in a tight window around $t_{\text{audio}}$:
  - **Wooden Bat Hit**: sharp high-frequency crack (`peak >= 0.30`, `hp_rms >= 0.020`) → `BAT HIT`.
  - **Leg / Pad Impact**: deflection with low high-frequency energy → `NO BAT (PAD)`.
  - **Wide / Unhit Delivery**: no deflection and flat audio → `NO CONTACT`.

### Stage 5: Monocular 3D Trajectory Fitting ([`src/physics.py`](src/physics.py))
- **Pre-Bounce 3D Parabola**: Fits $(X_0, Y_0, Z_0, v_x, v_y, v_z)$ under $g = 9.81\text{ m/s}^2$ using robust nonlinear least squares (`soft_l1`), jointly minimizing 2D reprojection error $(u, v)$, apparent radius error $r_{\text{perp}} \approx f R_{\text{ball}} / Z$, and the floor-contact constraint $Y(t_{\text{bounce}}) = R_{\text{ball}}$.
- **Post-Bounce 3D Fit**: Anchored at the exact sub-frame 3D bounce point $(X_b, R_{\text{ball}}, Z_b)$. Fits post-bounce velocity $(v'_x, v'_y, v'_z)$ with physically bounded hardwood-floor restitution ($v'_z \in [0.72, 0.98] v_z$, $v'_y \in [0.40, 0.95] |v_{y-}|$). Falls back to calibrated wood-floor restitution when fewer than 3 post-bounce frames occur before impact.
- **False-Track Rejection**: Any candidate with mean 2D reprojection error $> 35\text{ px}$ (e.g., picking up the phone at the end of recording) is automatically discarded.

### Stage 6: Law 36 LBW Evaluation & Broadcast Rendering ([`src/render.py`](src/render.py), [`src/make_viewer.py`](src/make_viewer.py))
- Evaluates **UltraEdge**, **Pitching**, **Impact**, and **Wickets** under Law 36 (with Umpire's Call tolerance = 1 ball radius $R_{\text{ball}} = 3.35\text{ cm}$).
- Renders 0.25× slow-motion H.264 MP4 replays with an animated 4-stage DRS freeze-frame reveal (`ULTRAEDGE` waveform → `PITCHING` → `IMPACT` → `WICKETS` + front-on `STUMP VIEW`), side/top-down diagnostic PNGs, and a self-contained `viewer.html` with external controls and frame-by-frame stepping.

---

## 4. Roadmap (Phase 2 — Live Phone App)
1. **Mobile Web App (PWA) or Native Android (Kotlin + CameraX)** running directly on the phone beside the bowler.
2. Continuous ring buffer (live 60–120 fps camera + microphone) with auto-trigger on each bowled ball.
3. On-device 3D fit + instant slow-motion DRS replay right after every appeal.
4. Optional visual bat-vs-pad segmentation to complement UltraEdge in noisy environments.
