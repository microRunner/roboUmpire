"""Render Hawk-Eye slow-motion replay videos and diagnostic side/top-down summary images."""

import json
import math
import subprocess
from pathlib import Path
from typing import List

import cv2
import numpy as np

from calibrate import CalibrationResult, ensure_portrait
from config import DEFAULT_CONFIG, SetupConfig
from physics import Point3D, TrajectoryResult
from tracker import BallDetection, DeliveryTrack


VERDICT_COLORS = {
    "HITTING": (40, 40, 235),     # Red (BGR)
    "CLIPPING": (0, 180, 255),    # Amber/Orange (BGR)
    "MISSING": (60, 210, 60),     # Green (BGR)
}

DRS_STATUS_COLORS = {
    "OUT": (35, 35, 220),           # TV DRS Red (supports OUT)
    "UMPIRES_CALL": (0, 165, 245),  # TV DRS Amber
    "NOT_OUT": (50, 185, 55),       # TV DRS Green (supports NOT OUT)
}


def draw_drs_panel(
    vis: np.ndarray,
    cal: CalibrationResult,
    traj: TrajectoryResult,
    reveal_stage: int = 4,
) -> None:
    """Draw TV broadcast DRS panel (ULTRAEDGE + waveform, PITCHING, IMPACT, WICKETS) + Stump View."""
    lbw = traj.lbw
    if lbw is None:
        return

    h, w = vis.shape[:2]
    px = w - 340
    py = 195
    bw = 315
    bh = 62
    gap = 10

    # --- 0. UltraEdge waveform strip at the top of the DRS panel ---
    if traj.ultraedge is not None and traj.ultraedge.waveform and reveal_stage >= 1:
        uh = 76
        overlay = vis.copy()
        cv2.rectangle(overlay, (px, py), (px + bw, py + uh), (14, 16, 22), -1)
        cv2.addWeighted(overlay, 0.86, vis, 0.14, 0, vis)
        cv2.rectangle(vis, (px, py), (px + bw, py + uh), (210, 210, 220), 2)

        ue_col = DRS_STATUS_COLORS.get(lbw.ultraedge_status, (100, 100, 100))
        cv2.putText(vis, "ULTRAEDGE", (px + 10, py + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 240), 1, cv2.LINE_AA)
        cv2.rectangle(vis, (px + 140, py + 5), (px + bw - 6, py + 26), ue_col, -1)
        cv2.putText(vis, lbw.ultraedge, (px + 148, py + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw centered acoustic Snicko waveform
        wf = traj.ultraedge.waveform
        mid_y = py + 52
        cv2.line(vis, (px + 10, mid_y), (px + bw - 10, mid_y), (70, 80, 90), 1)
        # Vertical impact cursor line at center
        cv2.line(vis, (px + bw // 2, py + 31), (px + bw // 2, py + uh - 5), (0, 220, 255), 1)
        n_b = len(wf)
        wave_col = (80, 255, 120) if traj.ultraedge.bat_detected else (180, 210, 230)
        for i, amp in enumerate(wf):
            wx = px + 10 + int(i * (bw - 20) / max(1, n_b - 1))
            half_bar = int(min(1.0, amp / 0.65) * 20)
            cv2.line(vis, (wx, mid_y - half_bar), (wx, mid_y + half_bar), wave_col, 2)

        py = py + uh + gap

    rows = [
        ("PITCHING", lbw.pitching, lbw.pitching_status),
        ("IMPACT", lbw.impact, lbw.impact_status),
        ("WICKETS", lbw.wickets, lbw.wickets_status),
    ]

    for idx, (label, val, status) in enumerate(rows):
        if idx + 1 >= reveal_stage:
            break
        y0 = py + idx * (bh + gap)
        box_col = DRS_STATUS_COLORS.get(status, (90, 90, 90))
        overlay = vis.copy()
        cv2.rectangle(overlay, (px, y0), (px + bw, y0 + bh), (20, 20, 28), -1)
        cv2.addWeighted(overlay, 0.82, vis, 0.18, 0, vis)
        cv2.rectangle(vis, (px + 115, y0 + 6), (px + bw - 6, y0 + bh - 6), box_col, -1)
        cv2.rectangle(vis, (px, y0), (px + bw, y0 + bh), (210, 210, 220), 2)
        cv2.putText(vis, label, (px + 10, y0 + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 220, 230), 2, cv2.LINE_AA)
        font_scale = 0.56 if len(val) <= 10 else 0.46
        cv2.putText(vis, val, (px + 124, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    # Front-on 3-stump target inset right below the 3 DRS boxes
    if reveal_stage >= 4:
        iy0 = py + 3 * (bh + gap) + 6
        iw, ih = bw, 205
        overlay = vis.copy()
        cv2.rectangle(overlay, (px, iy0), (px + iw, iy0 + ih), (18, 18, 26), -1)
        cv2.addWeighted(overlay, 0.84, vis, 0.16, 0, vis)
        cv2.rectangle(vis, (px, iy0), (px + iw, iy0 + ih), (210, 210, 220), 2)
        cv2.putText(vis, f"STUMP VIEW ({lbw.batter_hand})", (px + 12, iy0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 230), 1, cv2.LINE_AA)

        scale_m = min(240.0, 125.0 / max(0.25, cal.stump_height_m))
        cx_in = px + iw // 2
        floor_y = iy0 + ih - 22
        cv2.line(vis, (px + 14, floor_y), (px + iw - 14, floor_y), (120, 120, 130), 2)

        half_w_px = int((cal.stump_width_m / 2.0) * scale_m)
        stump_h_px = int(cal.stump_height_m * scale_m)
        top_y = floor_y - stump_h_px

        for sx in [cx_in - half_w_px, cx_in, cx_in + half_w_px]:
            cv2.rectangle(vis, (sx - 4, top_y), (sx + 4, floor_y), (55, 225, 65), -1)
        cv2.line(vis, (cx_in - half_w_px - 4, top_y), (cx_in + half_w_px + 4, top_y), (0, 150, 255), 4)

        off_x = px + 16 if lbw.batter_hand == "RHB" else px + iw - 54
        leg_x = px + iw - 54 if lbw.batter_hand == "RHB" else px + 16
        cv2.putText(vis, "OFF", (off_x, floor_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 165, 175), 1, cv2.LINE_AA)
        cv2.putText(vis, "LEG", (leg_x, floor_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 165, 175), 1, cv2.LINE_AA)

        bx = int(np.clip(cx_in + traj.stump_x_m * scale_m, px + 18, px + iw - 18))
        by = int(np.clip(floor_y - traj.stump_y_m * scale_m, iy0 + 36, floor_y - 6))
        br = max(6, int(DEFAULT_CONFIG.ball_radius_m * scale_m))
        b_col = DRS_STATUS_COLORS.get(lbw.wickets_status, (255, 255, 255))
        cv2.circle(vis, (bx, by), br, b_col, -1, cv2.LINE_AA)
        cv2.circle(vis, (bx, by), br, (255, 255, 255), 2, cv2.LINE_AA)


def draw_dashed_polyline(
    img: np.ndarray,
    pts: List[tuple],
    color: tuple,
    thickness: int = 4,
    dash_len: int = 12,
) -> None:
    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        p1, p2 = pts[i], pts[i + 1]
        if (i // 2) % 2 == 0:
            cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


def draw_hawkeye_overlay(
    frame: np.ndarray,
    cal: CalibrationResult,
    delivery: DeliveryTrack,
    traj: TrajectoryResult,
    up_to_time: float,
    show_prediction: bool = True,
    drs_stage: int = 0,
) -> np.ndarray:
    vis = frame.copy()
    v_color = VERDICT_COLORS.get(traj.verdict, (255, 255, 255))

    # 1. Translucent stump target zone
    overlay = vis.copy()
    sx1, sy1 = int(cal.stump_x_left), int(cal.stump_y_top)
    sx2, sy2 = int(cal.stump_x_right), int(cal.stump_y_bottom)
    cv2.rectangle(overlay, (sx1, sy1), (sx2, sy2), v_color, -1)
    cv2.addWeighted(overlay, 0.28, vis, 0.72, 0, vis)
    cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), v_color, 3, cv2.LINE_AA)

    # 2. Tracked pre-bounce and post-bounce fitted curve up to current frame time
    pre_pts = [
        (int(p.u), int(p.v))
        for p in traj.curve
        if p.phase == "tracked_pre" and p.t <= up_to_time
    ]
    post_pts = [
        (int(p.u), int(p.v))
        for p in traj.curve
        if p.phase == "tracked_post" and p.t <= up_to_time
    ]
    if len(pre_pts) >= 2:
        cv2.polylines(vis, [np.array(pre_pts, dtype=np.int32)], False, (255, 230, 0), 5, cv2.LINE_AA)
    if len(post_pts) >= 2:
        cv2.polylines(vis, [np.array(post_pts, dtype=np.int32)], False, (0, 230, 255), 5, cv2.LINE_AA)

    # Raw detections up to current frame time (small crisp dots)
    imp_idx = delivery.impact_idx if delivery.impact_idx is not None else len(delivery.detections) - 1
    for idx, d in enumerate(delivery.detections):
        if d.time_s > up_to_time:
            break
        col = (255, 255, 255) if idx <= imp_idx else (160, 160, 160)
        cv2.circle(vis, (int(d.u), int(d.v)), 5, col, -1, cv2.LINE_AA)

    # 3. Bounce marker on the floor
    if traj.bounce_point is not None and up_to_time >= traj.bounce_point.t:
        bx, by = int(traj.bounce_point.u), int(traj.bounce_point.v)
        cv2.ellipse(vis, (bx, by), (22, 7), 0, 0, 360, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(vis, "PITCH", (bx + 26, by + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    # 4. Impact marker & predicted trajectory after impact
    if traj.impact_point is not None and up_to_time >= traj.impact_point.t:
        ix, iy = int(traj.impact_point.u), int(traj.impact_point.v)
        cv2.circle(vis, (ix, iy), 14, (255, 80, 255), 3, cv2.LINE_AA)

        if show_prediction:
            pred_pts = [(int(p.u), int(p.v)) for p in traj.curve if p.phase == "predicted"]
            if pred_pts:
                pred_pts.insert(0, (ix, iy))
                draw_dashed_polyline(vis, pred_pts, v_color, thickness=6)

            # Predicted ball position at stump plane
            su, sv = int(traj.stump_u_px), int(traj.stump_v_px)
            r_stump_px = max(6, int(cal.apparent_radius_px(cal.camera_to_stumps_m, DEFAULT_CONFIG.ball_radius_m, traj.stump_y_m)))
            cv2.circle(vis, (su, sv), r_stump_px, v_color, -1, cv2.LINE_AA)
            cv2.circle(vis, (su, sv), r_stump_px, (255, 255, 255), 2, cv2.LINE_AA)

    # 5. Broadcast HUD banner at top
    h, w = vis.shape[:2]
    hud = vis.copy()
    cv2.rectangle(hud, (0, 0), (w, 175), (18, 18, 24), -1)
    cv2.addWeighted(hud, 0.78, vis, 0.22, 0, vis)

    # Verdict pill (full LBW decision when available)
    if traj.lbw is not None:
        dec_text = f"LBW: {traj.lbw.decision}"
        dec_col = (
            DRS_STATUS_COLORS["OUT"] if traj.lbw.decision == "OUT"
            else (DRS_STATUS_COLORS["UMPIRES_CALL"] if traj.lbw.decision == "UMPIRE'S CALL" else DRS_STATUS_COLORS["NOT_OUT"])
        )
        sub_line = f"{traj.lbw.reason}  |  {traj.verdict_detail}"
    else:
        dec_text = traj.verdict
        dec_col = v_color
        pitch_str = f"Pitch: {traj.pitch_z_m:.2f}m" if traj.pitch_z_m is not None else "Full toss"
        sub_line = f"{traj.verdict_detail}  |  {pitch_str}  |  Conf: {traj.confidence}"

    pill_w = 420 if len(dec_text) > 10 else 320
    cv2.rectangle(vis, (24, 24), (24 + pill_w, 92), dec_col, -1)
    f_sc = 1.15 if len(dec_text) > 12 else 1.3
    cv2.putText(vis, dec_text, (40, 72), cv2.FONT_HERSHEY_SIMPLEX, f_sc, (255, 255, 255), 3, cv2.LINE_AA)

    cv2.putText(
        vis,
        f"DELIVERY #{traj.delivery_id}  |  {traj.speed_kmh:.1f} km/h",
        (24 + pill_w + 22, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        sub_line,
        (24, 142),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )

    if drs_stage > 0:
        draw_drs_panel(vis, cal, traj, reveal_stage=drs_stage)

    return vis


def render_summary_image(
    bg_or_frame: np.ndarray,
    cal: CalibrationResult,
    delivery: DeliveryTrack,
    traj: TrajectoryResult,
    out_path: str,
) -> None:
    """Render side-by-side diagnostic PNG: Camera Hawk-Eye view + Side View (Z-Y) + Top-Down Pitch Map (Z-X)."""
    cam_vis = draw_hawkeye_overlay(
        bg_or_frame, cal, delivery, traj, up_to_time=1e9, show_prediction=True, drs_stage=4
    )
    # Resize camera view to 540x960
    cam_small = cv2.resize(cam_vis, (540, 960), interpolation=cv2.INTER_AREA)

    # Build right-hand diagnostic canvas (540x960): top half = Side View (Z vs Y), bottom half = Top-Down (Z vs X)
    panel = np.full((960, 540, 3), 24, dtype=np.uint8)
    v_color = VERDICT_COLORS.get(traj.verdict, (255, 255, 255))

    # --- Top panel: Side View (Z: 0..7.5m, Y: 0..2.4m) ---
    margin = 55
    sx0, sy0, sw, sh = margin, 60, 540 - 2 * margin, 360
    cv2.rectangle(panel, (sx0, sy0), (sx0 + sw, sy0 + sh), (45, 45, 55), -1)
    cv2.putText(panel, "SIDE VIEW (Height vs Distance)", (sx0, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)

    z_max = cal.camera_to_stumps_m + 0.6
    y_max = 2.4

    def map_zy(z: float, y: float) -> tuple:
        px = int(sx0 + (z / z_max) * sw)
        py = int(sy0 + sh - (y / y_max) * sh)
        return (px, py)

    # Grid & floor
    for zm in range(0, 8):
        p1, p2 = map_zy(zm, 0), map_zy(zm, y_max)
        cv2.line(panel, p1, p2, (60, 60, 72), 1)
        cv2.putText(panel, f"{zm}m", (p1[0] - 12, sy0 + sh + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
    for ym in [0.0, 0.5, 1.0, 1.5, 2.0]:
        p1, p2 = map_zy(0, ym), map_zy(z_max, ym)
        cv2.line(panel, p1, p2, (60, 60, 72), 1)
        cv2.putText(panel, f"{ym:.1f}m", (8, p1[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # Stumps vertical bar
    st_bot = map_zy(cal.camera_to_stumps_m, 0.0)
    st_top = map_zy(cal.camera_to_stumps_m, cal.stump_height_m)
    cv2.line(panel, st_bot, st_top, (60, 230, 60), 5)

    # Trajectory curve (side view)
    for i in range(len(traj.curve) - 1):
        p1, p2 = traj.curve[i], traj.curve[i + 1]
        c = (255, 230, 0) if p1.phase == "tracked_pre" else ((0, 230, 255) if p1.phase == "tracked_post" else v_color)
        if p1.phase != "predicted" or (i % 2 == 0):
            cv2.line(panel, map_zy(p1.z, p1.y), map_zy(p2.z, p2.y), c, 3, cv2.LINE_AA)

    if traj.bounce_point:
        cv2.circle(panel, map_zy(traj.bounce_point.z, traj.bounce_point.y), 6, (0, 255, 255), -1)
    if traj.impact_point:
        cv2.circle(panel, map_zy(traj.impact_point.z, traj.impact_point.y), 7, (255, 80, 255), 2)
    cv2.circle(panel, map_zy(cal.camera_to_stumps_m, traj.stump_y_m), 7, v_color, -1)

    # --- Bottom panel: Top-Down View (true 1:1 physical scale) ---
    tx0, ty0, tw, th = margin, 520, 540 - 2 * margin, 350
    cv2.rectangle(panel, (tx0, ty0), (tx0 + tw, ty0 + th), (45, 45, 55), -1)
    cv2.putText(panel, "TOP-DOWN VIEW (1:1 Scale)", (tx0, 498), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)

    # True 1:1 meters-per-pixel on both Z and X axes
    x_span = (th * 0.5) * (z_max / tw)

    def map_zx(z: float, x_abs: float) -> tuple:
        x_rel = x_abs - cal.stump_center_x_m
        px = int(tx0 + (z / z_max) * tw)
        py = int(ty0 + th * 0.5 + (x_rel / x_span) * (th * 0.5))
        return (px, py)

    # Distance & lateral grid (1m squares)
    for zm in range(0, 8):
        p1 = map_zx(zm, cal.stump_center_x_m - x_span)
        p2 = map_zx(zm, cal.stump_center_x_m + x_span)
        cv2.line(panel, p1, p2, (60, 60, 72), 1)
        cv2.putText(panel, f"{zm}m", (p1[0] - 12, ty0 + th + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 180, 180), 1)
    for xm in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]:
        if abs(xm) > x_span:
            continue
        p1 = map_zx(0, cal.stump_center_x_m + xm)
        p2 = map_zx(z_max, cal.stump_center_x_m + xm)
        cv2.line(panel, p1, p2, (60, 60, 72), 1)
        lbl = "0m" if xm == 0.0 else f"{xm:+.0f}m"
        cv2.putText(panel, lbl, (8, p1[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (165, 165, 165), 1)

    # Stump corridor shading
    half_w = cal.stump_width_m / 2.0
    c_tl = map_zx(0, cal.stump_center_x_m - half_w)
    c_br = map_zx(cal.camera_to_stumps_m, cal.stump_center_x_m + half_w)
    cv2.rectangle(panel, c_tl, c_br, (52, 72, 52), -1)
    cv2.line(panel, map_zx(0, cal.stump_center_x_m), map_zx(z_max, cal.stump_center_x_m), (85, 105, 85), 1)

    # OFF / LEG side labels (RHB: -X top = OFF, +X bottom = LEG; LHB: flipped)
    hand = traj.lbw.batter_hand if traj.lbw is not None else "RHB"
    top_side = "OFF" if hand == "RHB" else "LEG"
    bot_side = "LEG" if hand == "RHB" else "OFF"
    cv2.putText(panel, top_side, (tx0 + tw - 46, ty0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 165), 1, cv2.LINE_AA)
    cv2.putText(panel, bot_side, (tx0 + tw - 46, ty0 + th - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 165), 1, cv2.LINE_AA)

    # Camera position marker at (Z=0, X_abs=0)
    cam_px, cam_py = map_zx(0.0, 0.0)
    cam_py = max(ty0 + 10, min(ty0 + th - 10, cam_py))
    cv2.circle(panel, (cam_px + 5, cam_py), 4, (230, 180, 90), -1, cv2.LINE_AA)
    cv2.putText(panel, "CAM", (cam_px + 13, cam_py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 180, 90), 1, cv2.LINE_AA)

    # Three stump dots
    for frac in [-1.0, 0.0, 1.0]:
        cv2.circle(panel, map_zx(cal.camera_to_stumps_m, cal.stump_center_x_m + frac * half_w), 3, (60, 230, 60), -1)

    # Trajectory curve (top-down)
    for i in range(len(traj.curve) - 1):
        p1, p2 = traj.curve[i], traj.curve[i + 1]
        c = (255, 230, 0) if p1.phase == "tracked_pre" else ((0, 230, 255) if p1.phase == "tracked_post" else v_color)
        if p1.phase != "predicted" or (i % 2 == 0):
            cv2.line(panel, map_zx(p1.z, p1.x), map_zx(p2.z, p2.x), c, 3, cv2.LINE_AA)

    if traj.bounce_point:
        cv2.circle(panel, map_zx(traj.bounce_point.z, traj.bounce_point.x), 6, (0, 255, 255), -1)
    if traj.impact_point:
        cv2.circle(panel, map_zx(traj.impact_point.z, traj.impact_point.x), 7, (255, 80, 255), 2)
    cv2.circle(panel, map_zx(cal.camera_to_stumps_m, cal.stump_center_x_m + traj.stump_x_m), 7, v_color, -1)

    # Footer stats
    footer = f"Reproj err: {traj.reproj_err_px:.1f} px | Impact Z: {traj.impact_z_m:.2f} m | Stump X: {traj.stump_x_m*100:+.1f} cm, Y: {traj.stump_y_m*100:.1f} cm"
    cv2.putText(panel, footer, (20, 935), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)

    combined = np.hstack([cam_small, panel])
    cv2.imwrite(out_path, combined)


def render_delivery_replay(
    video_path: str,
    cal: CalibrationResult,
    delivery: DeliveryTrack,
    traj: TrajectoryResult,
    out_mp4: str,
    out_summary_png: str,
) -> None:
    """Render slow-motion (0.25x = 15fps) Hawk-Eye MP4 + diagnostic summary PNG for one delivery."""
    start_f = max(0, delivery.start_frame - 8)
    end_f = delivery.end_frame + 12
    n_frames = end_f - start_f + 1

    w_full, h_full = cal.width, cal.height
    out_w, out_h = 540, 960
    frame_bytes = w_full * h_full * 3

    # Pipe raw frames directly from ffmpeg decode -> overlay -> ffmpeg H.264 encode (zero temp files, 1 decode + 1 encode)
    dec_cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{start_f / cal.fps:.4f}",
        "-i", video_path,
        "-frames:v", str(n_frames),
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-",
    ]
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", "15",
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_mp4,
    ]
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 2)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=out_w * out_h * 3 * 4)

    impact_frame_img = None
    imp_idx = delivery.impact_idx if delivery.impact_idx is not None else len(delivery.detections) - 1
    imp_frame_num = delivery.detections[imp_idx].frame_idx
    last_vis = None

    try:
        for offset in range(n_frames):
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = ensure_portrait(np.frombuffer(raw, dtype=np.uint8).reshape((h_full, w_full, 3)).copy())
            f_idx = start_f + offset
            if f_idx == imp_frame_num:
                impact_frame_img = frame.copy()

            t_s = f_idx / cal.fps
            vis = draw_hawkeye_overlay(frame, cal, delivery, traj, up_to_time=t_s, show_prediction=True)
            last_vis = vis
            enc_proc.stdin.write(cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA).tobytes())

        # Animated TV DRS reveal on freeze frame (3.5 seconds @ 15fps):
        # Stage 1 (ULTRAEDGE) -> Stage 2 (PITCHING) -> Stage 3 (IMPACT) -> Stage 4 (WICKETS + STUMP VIEW)
        if last_vis is not None:
            base_freeze = impact_frame_img if impact_frame_img is not None else last_vis
            for stage, n_rep in [(1, 10), (2, 8), (3, 8), (4, 26)]:
                freeze = draw_hawkeye_overlay(
                    base_freeze, cal, delivery, traj, up_to_time=1e9, show_prediction=True, drs_stage=stage
                )
                freeze_bytes = cv2.resize(freeze, (out_w, out_h), interpolation=cv2.INTER_AREA).tobytes()
                for _ in range(n_rep):
                    enc_proc.stdin.write(freeze_bytes)

            render_summary_image(base_freeze, cal, delivery, traj, out_summary_png)
    finally:
        if dec_proc.stdout:
            dec_proc.stdout.close()
        dec_proc.wait()
        if enc_proc.stdin:
            enc_proc.stdin.close()
        enc_proc.wait()
