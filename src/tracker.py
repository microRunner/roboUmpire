"""Delivery auto-segmentation, 2D yellow-ball tracking, and bounce/impact event detection."""

import json
import math
import queue
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from calibrate import CalibrationResult, ensure_portrait


@dataclass
class BallDetection:
    frame_idx: int
    time_s: float
    u: float          # Full-res X pixel
    v: float          # Full-res Y pixel
    r_perp: float     # Full-res perpendicular radius (motion-blur invariant)
    area_px: float    # Full-res mask area
    score: float      # Color/motion confidence


@dataclass
class DeliveryTrack:
    delivery_id: int
    start_frame: int
    end_frame: int
    detections: List[BallDetection] = field(default_factory=list)
    bounce_idx: Optional[int] = None   # Index into detections list
    impact_idx: Optional[int] = None   # Index into detections list (last clean pre-impact detection)
    impact_reason: str = "none"        # "deflection", "occlusion", or "reached_stumps"


_KERNEL_OPEN = np.ones((2, 2), np.uint8)
_KERNEL_CLOSE = np.ones((3, 3), np.uint8)
_HSV_LOW = np.array([18, 35, 75], dtype=np.uint8)
_HSV_HIGH = np.array([48, 255, 255], dtype=np.uint8)


def yellow_ball_mask(bgr: np.ndarray) -> np.ndarray:
    """Return binary mask of optic-yellow tennis ball pixels (works on dark door & bright glass)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Broad optic-yellow/lime hue range (20..48 in OpenCV 0..179 scale)
    # Kept below neon-green stump hue (~55..75)
    hsv_mask = cv2.inRange(hsv, _HSV_LOW, _HSV_HIGH)

    # Yellow-ness check in BGR: both G and R notably exceed B
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    bgr_yellow = ((g - b) > 16) & ((r - b) > 10) & ((g - r) > -25) & ((g - r) < 55)

    return cv2.bitwise_and(hsv_mask, bgr_yellow.view(np.uint8) * 255)


def _max_channel_absdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact channel-wise max(|a - b|) using fast OpenCV SIMD ops."""
    d = cv2.absdiff(a, b)
    return cv2.max(d[:, :, 0], cv2.max(d[:, :, 1], d[:, :, 2]))


def detect_candidates_in_frame(
    frame_small: np.ndarray,
    prev_small: np.ndarray,
    bg_small: np.ndarray,
    scale: float,
    cal: CalibrationResult,
) -> List[Tuple[float, float, float, float, float]]:
    """Find yellow moving ball candidates: returns list of (u_full, v_full, r_perp_full, area_full, score)."""
    diff_bg = _max_channel_absdiff(frame_small, bg_small)
    diff_prev = _max_channel_absdiff(frame_small, prev_small)
    m_bg = cv2.threshold(diff_bg, 20, 255, cv2.THRESH_BINARY)[1]
    m_prev = cv2.threshold(diff_prev, 12, 255, cv2.THRESH_BINARY)[1]
    motion = cv2.bitwise_and(m_bg, m_prev)

    # Exact ROI optimization: combined = motion & ymask is guaranteed 0 outside motion's bounding box
    if cv2.countNonZero(motion) < 8:
        return []
    mx, my, mw, mh = cv2.boundingRect(motion)
    fh, fw = frame_small.shape[:2]
    rx0 = max(0, mx - 2)
    ry0 = max(0, my - 2)
    rx1 = min(fw, mx + mw + 2)
    ry1 = min(fh, my + mh + 2)

    roi_frame = frame_small[ry0:ry1, rx0:rx1]
    roi_motion = motion[ry0:ry1, rx0:rx1]
    ymask = yellow_ball_mask(roi_frame)
    combined = cv2.bitwise_and(roi_motion, ymask)
    if cv2.countNonZero(combined) < 8:
        return []
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, _KERNEL_OPEN)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, _KERNEL_CLOSE)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inv_scale = 1.0 / scale

    raw_cands = []
    for cnt in contours:
        area_s = cv2.contourArea(cnt)
        if area_s < 8 or area_s > 4500:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 4.5:
            continue

        M = cv2.moments(cnt)
        if M["m00"] <= 0:
            continue
        cx_f = (M["m10"] / M["m00"] + rx0) * inv_scale
        cy_f = (M["m01"] / M["m00"] + ry0) * inv_scale

        # Perpendicular radius = half of minor axis of rotated min-area rectangle
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        r_perp = 0.5 * min(rw, rh) * inv_scale
        if r_perp < 3.5 or r_perp > 85.0:
            continue

        # Color quality score: mean (G - B) inside bounding crop
        crop = roi_frame[by : by + bh, bx : bx + bw]
        crop_m = combined[by : by + bh, bx : bx + bw]
        mean_bgr = cv2.mean(crop, mask=crop_m)
        yellow_strength = (mean_bgr[1] - mean_bgr[0]) + 0.5 * (mean_bgr[2] - mean_bgr[0])
        if yellow_strength < 22:
            continue

        raw_cands.append((cx_f, cy_f, r_perp, area_s * inv_scale * inv_scale, yellow_strength))

    # Reject glossy wood-floor reflections:
    # If two candidates have similar X (|du| < 50 px) and one is clearly below the floor/stump line
    # while the other is above it and stronger, drop the lower reflection.
    filtered = []
    for i, c in enumerate(raw_cands):
        u_i, v_i, r_i, a_i, s_i = c
        is_reflection = False
        for j, o in enumerate(raw_cands):
            if i == j:
                continue
            u_j, v_j, r_j, a_j, s_j = o
            if abs(u_i - u_j) < max(45.0, 2.5 * r_j) and v_i > v_j + 15.0:
                if v_i > cal.horizon_y_px and s_i <= s_j * 1.15:
                    is_reflection = True
                    break
        if not is_reflection:
            filtered.append(c)
    return filtered


def scan_and_track_deliveries(
    video_path: str,
    bg_full: np.ndarray,
    cal: CalibrationResult,
    scale: float = 0.5,
) -> List[DeliveryTrack]:
    """Scan full video sequentially via fast multi-threaded ffmpeg pipe and extract bowled deliveries."""
    fps = cal.fps

    h_full, w_full = bg_full.shape[:2]
    w_s, h_s = int(w_full * scale), int(h_full * scale)
    bg_small = cv2.resize(bg_full, (w_s, h_s), interpolation=cv2.INTER_AREA)

    cmd = [
        "ffmpeg", "-v", "error",
        "-i", video_path,
        "-vf", f"scale={w_s}:{h_s}",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w_s * h_s * 3 * 4)
    frame_bytes = w_s * h_s * 3

    # Prefetch decoded frames in a background thread to overlap FFmpeg decode with OpenCV tracking
    frame_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=16)

    def _reader() -> None:
        try:
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame_q.put(np.frombuffer(raw, dtype=np.uint8).reshape((h_s, w_s, 3)))
        finally:
            frame_q.put(None)

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()

    active_tracks: List[List[BallDetection]] = []
    finished_tracks: List[List[BallDetection]] = []

    prev_small = None
    frame_idx = 0

    try:
        while True:
            frame_small = frame_q.get()
            if frame_small is None:
                break

            if prev_small is not None:
                cands = detect_candidates_in_frame(frame_small, prev_small, bg_small, scale, cal)
                t_s = frame_idx / fps

                used_cands = set()
                still_active = []

                for trk in active_tracks:
                    last = trk[-1]
                    dt_frames = frame_idx - last.frame_idx
                    if dt_frames > 6:
                        finished_tracks.append(trk)
                        continue

                    if len(trk) >= 2:
                        p1, p2 = trk[-2], trk[-1]
                        df = max(1, p2.frame_idx - p1.frame_idx)
                        pu = p2.u + (p2.u - p1.u) / df * dt_frames
                        pv = p2.v + (p2.v - p1.v) / df * dt_frames
                    else:
                        pu, pv = last.u, last.v

                    max_gate = 140.0 + 45.0 * dt_frames
                    best_j = -1
                    best_dist = max_gate
                    for j, c in enumerate(cands):
                        if j in used_cands:
                            continue
                        dist = math.hypot(c[0] - pu, c[1] - pv)
                        if dist < best_dist:
                            best_dist = dist
                            best_j = j

                    if best_j >= 0:
                        c = cands[best_j]
                        used_cands.add(best_j)
                        trk.append(BallDetection(frame_idx, t_s, c[0], c[1], c[2], c[3], c[4]))
                    still_active.append(trk)

                for j, c in enumerate(cands):
                    if j not in used_cands:
                        still_active.append([BallDetection(frame_idx, t_s, c[0], c[1], c[2], c[3], c[4])])

                active_tracks = still_active

            prev_small = frame_small
            frame_idx += 1
            if frame_idx % 1000 == 0:
                print(f"  ...scanned {frame_idx} frames ({frame_idx/fps:.1f}s)", flush=True)
    finally:
        proc.stdout.close()
        proc.wait()

    finished_tracks.extend(active_tracks)

    # Filter finished tracks to keep actual bowled deliveries:
    # - Handles bowlers running in front of the camera holding the ball before release
    #   by finding the release apex (local min v < 0.50*H) right before a rapid downward drop.
    # - Close to camera at release (r_perp >= 12 px in first 5 post-release detections)
    # - Drops rapidly downward in first 5 frames (> 140 px)
    # - Shrinks in apparent size as it travels toward stumps
    deliveries: List[DeliveryTrack] = []
    for raw_trk in finished_tracks:
        if len(raw_trk) < 12:
            continue

        # Trim any pre-release run-up (e.g. bowler walking in front of lens holding the ball):
        # find the earliest index k where ball is high in frame (v < 0.50*H) and drops > 140px in next 4 frames.
        trk = None
        for k in range(0, len(raw_trk) - 10):
            vk = raw_trk[k].v
            if vk >= cal.height * 0.50:
                continue
            v_drop_k = raw_trk[min(k + 4, len(raw_trk) - 1)].v - vk
            if v_drop_k > 140.0:
                # Step back 1-2 frames if still descending from a higher apex right before k
                while k > 0 and raw_trk[k - 1].v < raw_trk[k].v and (raw_trk[k].frame_idx - raw_trk[k - 1].frame_idx) <= 2:
                    k -= 1
                trk = raw_trk[k:]
                break
        if trk is None or len(trk) < 12:
            continue

        r_start = max(d.r_perp for d in trk[:5])
        r_mid = np.median([d.r_perp for d in trk[min(15, len(trk)-4):min(25, len(trk))]])
        v_start = trk[0].v
        v_drop = trk[min(4, len(trk) - 1)].v - v_start
        v_max = max(d.v for d in trk)

        if (
            v_start < cal.height * 0.50
            and r_start >= 12.0
            and r_start > r_mid * 1.15
            and v_drop > 140.0
            and v_max > min(cal.height * 0.75, cal.stump_y_bottom - 40.0)
        ):
            if deliveries and trk[0].frame_idx < deliveries[-1].end_frame + 30:
                if len(trk) > len(deliveries[-1].detections):
                    deliveries[-1] = DeliveryTrack(
                        delivery_id=deliveries[-1].delivery_id,
                        start_frame=trk[0].frame_idx,
                        end_frame=trk[-1].frame_idx,
                        detections=trk,
                    )
                continue
            deliveries.append(
                DeliveryTrack(
                    delivery_id=len(deliveries) + 1,
                    start_frame=trk[0].frame_idx,
                    end_frame=trk[-1].frame_idx,
                    detections=trk,
                )
            )

    for d in deliveries:
        detect_bounce_and_impact(d, cal)

    return deliveries


def detect_bounce_and_impact(delivery: DeliveryTrack, cal: CalibrationResult) -> None:
    """Identify the FIRST floor bounce and the bat/pad impact detection index."""
    dets = delivery.detections
    n = len(dets)
    if n < 6:
        return

    # 1. Detect FIRST floor bounce: local maximum in v near the floor (anchored to stump base)
    # with downward motion before and upward reversal immediately after.
    floor_min_v = cal.stump_y_bottom - 20.0
    first_bounce = None
    for i in range(5, min(n - 2, 58)):
        if dets[i].v < floor_min_v:
            continue
        if dets[i].v >= dets[i - 1].v and dets[i].v >= dets[i + 1].v:
            dv_before = (dets[i].v - dets[max(0, i - 4)].v) / max(1, dets[i].frame_idx - dets[max(0, i - 4)].frame_idx)
            dv_after = (dets[min(n - 1, i + 2)].v - dets[i].v) / max(1, dets[min(n - 1, i + 2)].frame_idx - dets[i].frame_idx)
            if dv_before > 5.0 and dv_after < -2.0:
                first_bounce = i
                break

    delivery.bounce_idx = first_bounce

    # 2. Detect bat/pad/door impact (deflection or occlusion) after bounce.
    # Skip any floor-reflection snap-back frame immediately after first_bounce
    # (when tracker briefly locked onto glossy floor reflection and jumps up >45px in 1 frame).
    start_search = (first_bounce + 2) if first_bounce is not None else max(6, n // 2)
    if first_bounce is not None:
        for k in range(first_bounce + 1, min(n - 2, first_bounce + 5)):
            dv_k = (dets[k].v - dets[k - 1].v) / max(1, dets[k].frame_idx - dets[k - 1].frame_idx)
            if dv_k < -45.0:
                start_search = max(start_search, k + 2)
                break
    impact_idx = None
    reason = "end_of_track"

    for i in range(start_search, n - 1):
        p_prev = dets[i - 1]
        p_curr = dets[i]
        p_next = dets[i + 1]

        # Sudden gap/occlusion behind batsman or door
        if p_next.frame_idx - p_curr.frame_idx >= 4:
            impact_idx = i
            reason = "occlusion"
            break

        dt1 = max(1, p_curr.frame_idx - p_prev.frame_idx)
        dt2 = max(1, p_next.frame_idx - p_curr.frame_idx)

        du_prev = (p_curr.u - p_prev.u) / dt1
        du_next = (p_next.u - p_curr.u) / dt2
        dv_prev = (p_curr.v - p_prev.v) / dt1
        dv_next = (p_next.v - p_curr.v) / dt2

        du_jump = abs(du_next - du_prev)
        dv_jump = dv_next - dv_prev  # Gravity alone adds only ~1.5-2.5 px/frame^2
        dr_next = p_next.r_perp - p_curr.r_perp

        # 2-frame horizontal slope break catches softer pad/leg deflections split across 2 frames
        du_jump2 = 0.0
        if i >= start_search + 1 and i + 2 < n:
            dt_b2 = max(1, p_curr.frame_idx - dets[i - 2].frame_idx)
            dt_f2 = max(1, dets[i + 2].frame_idx - p_curr.frame_idx)
            du_b2 = (p_curr.u - dets[i - 2].u) / dt_b2
            du_f2 = (dets[i + 2].u - p_curr.u) / dt_f2
            du_jump2 = abs(du_f2 - du_b2)

        if du_jump > 6.5 or du_jump2 > 3.6 or abs(dv_jump) > 11.0 or dr_next > 3.5:
            impact_idx = i
            reason = "deflection"
            break

    delivery.impact_idx = impact_idx if impact_idx is not None else (n - 1)
    delivery.impact_reason = reason


def save_tracks(deliveries: List[DeliveryTrack], out_path: str) -> None:
    data = [asdict(d) for d in deliveries]
    Path(out_path).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    cal_data = json.loads(Path("output/calibration.json").read_text())
    cal = CalibrationResult(**cal_data)
    bg = cv2.imread("output/background.jpg")
    deliveries = scan_and_track_deliveries("samples/sample_hallway.mp4", bg, cal)
    save_tracks(deliveries, "output/tracks.json")
    print(f"Detected {len(deliveries)} deliveries:")
    for d in deliveries:
        b_str = f"bounce@f{d.detections[d.bounce_idx].frame_idx}" if d.bounce_idx is not None else "no-bounce"
        i_str = f"impact@f{d.detections[d.impact_idx].frame_idx}({d.impact_reason})" if d.impact_idx is not None else "none"
        print(
            f"  Delivery #{d.delivery_id}: frames {d.start_frame}..{d.end_frame} "
            f"({d.start_frame/cal.fps:.2f}s..{d.end_frame/cal.fps:.2f}s), "
            f"{len(d.detections)} pts, {b_str}, {i_str}"
        )
