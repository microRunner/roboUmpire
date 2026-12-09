"""Scene calibration: static background extraction, neon-green stump detection, and camera geometry."""

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from config import DEFAULT_CONFIG, SetupConfig


@dataclass
class CalibrationResult:
    width: int
    height: int
    fps: float
    # Stump bounding box in full-resolution portrait coordinates
    stump_x_left: float
    stump_x_right: float
    stump_y_top: float
    stump_y_bottom: float
    # Camera intrinsics & extrinsics
    focal_px: float
    cx: float
    cy: float
    pitch_rad: float
    camera_height_m: float
    camera_to_stumps_m: float
    stump_height_m: float
    stump_width_m: float
    stump_center_x_m: float
    horizon_y_px: float
    yaw_rad: float = 0.0

    def project_3d_to_2d(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Project world (X right, Y up from floor, Z forward along pitch) to (u, v, z_cam)."""
        dx = x
        dy = y - self.camera_height_m
        dz = z
        cyw = math.cos(self.yaw_rad)
        syw = math.sin(self.yaw_rad)
        x1 = dx * cyw - dz * syw
        z1 = dx * syw + dz * cyw
        ct = math.cos(self.pitch_rad)
        st = math.sin(self.pitch_rad)
        xc = x1
        zc = z1 * ct + dy * st
        yc = -dy * ct + z1 * st
        if zc <= 1e-4:
            return (float("nan"), float("nan"), zc)
        u = self.cx + self.focal_px * (xc / zc)
        v = self.cy + self.focal_px * (yc / zc)
        return (u, v, zc)

    def floor_point_from_pixel(self, u: float, v: float, y_world: float = 0.0) -> Tuple[float, float, float]:
        """Intersect camera ray through (u, v) with horizontal plane Y = y_world."""
        rx = (u - self.cx) / self.focal_px
        ry = (v - self.cy) / self.focal_px
        rz = 1.0
        ct = math.cos(self.pitch_rad)
        st = math.sin(self.pitch_rad)
        x1_dir = rx
        dy_dir = -ry * ct + rz * st
        z1_dir = ry * st + rz * ct
        cyw = math.cos(self.yaw_rad)
        syw = math.sin(self.yaw_rad)
        dx_dir = x1_dir * cyw + z1_dir * syw
        dz_dir = -x1_dir * syw + z1_dir * cyw
        if abs(dy_dir) < 1e-6:
            return (float("nan"), y_world, float("nan"))
        t = (y_world - self.camera_height_m) / dy_dir
        return (t * dx_dir, y_world, t * dz_dir)

    def apparent_radius_px(self, z: float, radius_m: float, y: float = 0.0) -> float:
        """Expected apparent pixel radius of a sphere of radius_m at (stump_center_x, y, z)."""
        dy = y - self.camera_height_m
        z1 = self.stump_center_x_m * math.sin(self.yaw_rad) + z * math.cos(self.yaw_rad)
        zc = z1 * math.cos(self.pitch_rad) + dy * math.sin(self.pitch_rad)
        if zc <= 1e-4:
            return float("nan")
        return self.focal_px * radius_m / zc

    def with_yaw(self, yaw_rad: float) -> "CalibrationResult":
        """Return a copy of this calibration updated with a new yaw_rad and consistent stump X/width."""
        stump_cx_px = 0.5 * (self.stump_x_left + self.stump_x_right)
        rx = (stump_cx_px - self.cx) / self.focal_px
        dy_s = 0.5 * self.stump_height_m - self.camera_height_m
        cp, sp = math.cos(self.pitch_rad), math.sin(self.pitch_rad)
        cyw, syw = math.cos(yaw_rad), math.sin(yaw_rad)
        z_s = self.camera_to_stumps_m
        stump_center_x_m = (z_s * (syw + rx * cyw * cp) + rx * dy_s * sp) / (cyw - rx * syw * cp)
        z1_stump = stump_center_x_m * syw + z_s * cyw
        z_cam_stump = z1_stump * cp + dy_s * sp
        stump_width_m = (self.stump_x_right - self.stump_x_left) * z_cam_stump / (self.focal_px * max(0.5, cyw))
        return CalibrationResult(
            width=self.width,
            height=self.height,
            fps=self.fps,
            stump_x_left=self.stump_x_left,
            stump_x_right=self.stump_x_right,
            stump_y_top=self.stump_y_top,
            stump_y_bottom=self.stump_y_bottom,
            focal_px=self.focal_px,
            cx=self.cx,
            cy=self.cy,
            pitch_rad=self.pitch_rad,
            camera_height_m=self.camera_height_m,
            camera_to_stumps_m=self.camera_to_stumps_m,
            stump_height_m=self.stump_height_m,
            stump_width_m=stump_width_m,
            stump_center_x_m=stump_center_x_m,
            horizon_y_px=self.horizon_y_px,
            yaw_rad=yaw_rad,
        )


def ensure_portrait(frame: np.ndarray) -> np.ndarray:
    """Ensure frame is portrait (height > width)."""
    h, w = frame.shape[:2]
    if w > h:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def _probe_video_meta(video_path: str) -> Tuple[int, int, float, float]:
    """Fast ffprobe for (width, height, fps, duration_s) in portrait-aware display dimensions."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration:stream_side_data=rotation:format=duration",
        "-of", "json", video_path,
    ]
    out = subprocess.check_output(cmd, text=True)
    info = json.loads(out)
    st = info["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    rot = 0
    for sd in st.get("side_data_list", []):
        if "rotation" in sd:
            rot = abs(int(sd["rotation"]))
    if rot in (90, 270):
        w, h = h, w
    num, den = st.get("r_frame_rate", "60/1").split("/")
    fps = float(num) / max(1.0, float(den))
    dur = float(st.get("duration") or info.get("format", {}).get("duration") or 0.0)
    return w, h, fps, dur


def _stump_color_mask(hsv: np.ndarray) -> np.ndarray:
    """Mask neon-green or bright-yellow stumps while rejecting wood floor reflections."""
    green = cv2.inRange(hsv, np.array([35, 90, 70]), np.array([85, 255, 255]))
    yellow = cv2.inRange(hsv, np.array([18, 135, 70]), np.array([35, 255, 255]))
    return cv2.bitwise_or(green, yellow)


def extract_clean_background(video_path: str, sample_count: int = 25) -> Tuple[np.ndarray, float]:
    """Compute a clean static background frame quickly via keyframe-only ffmpeg decode."""
    w, h, fps, dur = _probe_video_meta(video_path)
    # Fast path: decode ONLY keyframes (I-frames), auto-rotated by ffmpeg, subsample to ~35 frames
    frames = []
    green_scores = []

    cmd = [
        "ffmpeg", "-v", "error",
        "-skip_frame", "nokey",
        "-i", video_path,
        "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 2)
    frame_bytes = w * h * 3
    all_keyframes = []
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            all_keyframes.append(np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy())
    finally:
        proc.stdout.close()
        proc.wait()

    # Subsample evenly to at most max(sample_count, 35) frames
    max_samples = max(sample_count, 35)
    if len(all_keyframes) > max_samples:
        idxs = np.linspace(0, len(all_keyframes) - 1, max_samples, dtype=int)
        all_keyframes = [all_keyframes[i] for i in idxs]

    if len(all_keyframes) >= 5:
        for frame in all_keyframes:
            frame = ensure_portrait(frame)
            fh, fw = frame.shape[:2]
            roi = frame[int(fh * 0.65):int(fh * 0.88), int(fw * 0.35):int(fw * 0.65)]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = _stump_color_mask(hsv)
            green_scores.append(int(np.count_nonzero(mask)))
            frames.append(frame)
    else:
        # Fallback for short clips with few keyframes
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or fps or 60.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        candidate_indices = np.linspace(0, max(0, total_frames - 1), max_samples, dtype=int)
        for idx in candidate_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            frame = ensure_portrait(frame)
            fh, fw = frame.shape[:2]
            roi = frame[int(fh * 0.65):int(fh * 0.88), int(fw * 0.35):int(fw * 0.65)]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = _stump_color_mask(hsv)
            green_scores.append(int(np.count_nonzero(mask)))
            frames.append(frame)
        cap.release()

    if not frames:
        raise RuntimeError("No frames could be read from video.")

    # Keep top frames that have near-maximum green stump visibility (avoids averaging in batsman)
    order = np.argsort(green_scores)[::-1]
    max_g = green_scores[order[0]]
    keep = [frames[i] for i in order if green_scores[i] >= max_g * 0.85][:10]
    if not keep:
        keep = [frames[order[0]]]
    bg = np.median(np.stack(keep, axis=0), axis=0).astype(np.uint8)
    return bg, fps


def detect_stumps(bg: np.ndarray) -> Tuple[float, float, float, float]:
    """Auto-detect the yellow or neon-green stumps bounding box in full-res portrait coordinates."""
    h, w = bg.shape[:2]
    y0, y1 = int(h * 0.60), int(h * 0.90)
    x0, x1 = int(w * 0.30), int(w * 0.70)
    roi = bg[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Yellow or neon-green poles
    green_mask = _stump_color_mask(hsv)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Find contours and keep tall vertical pole-like components
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bh >= 30 and bh > bw * 1.5 and cv2.contourArea(cnt) >= 80:
            boxes.append((bx, by, bx + bw, by + bh))

    if not boxes:
        raise RuntimeError("Could not auto-detect yellow or neon-green stumps in background frame.")

    # Keep boxes clustered near the largest/tallest pole
    boxes.sort(key=lambda b: (b[3] - b[1]), reverse=True)
    ref = boxes[0]
    ref_cx = 0.5 * (ref[0] + ref[2])
    ref_h = ref[3] - ref[1]
    cluster = [
        b for b in boxes
        if abs(0.5 * (b[0] + b[2]) - ref_cx) < ref_h * 1.2
    ]

    sx_l = min(b[0] for b in cluster) + x0
    sx_r = max(b[2] for b in cluster) + x0
    sy_t = min(b[1] for b in cluster) + y0
    sy_b = max(b[3] for b in cluster) + y0
    return (float(sx_l), float(sx_r), float(sy_t), float(sy_b))


def solve_camera_geometry(
    width: int,
    height: int,
    stump_box: Tuple[float, float, float, float],
    cfg: SetupConfig = DEFAULT_CONFIG,
) -> Tuple[float, float, float, float]:
    """Solve focal_px and pitch_rad from stump top/bottom pixels and known physical geometry.

    Note: In a pinhole camera tilted by pitch theta:
      v_bot - cy = f * tan(theta + alpha_0),  alpha_0 = atan(cam_h / Z_s)
      v_top - cy = f * tan(theta - alpha_1),  alpha_1 = atan((H_s - cam_h) / Z_s)
    With 2 equations in (f, theta), we solve cleanly using a 1D search over theta
    anchored by the exact ratio (v_bot - cy) / (v_top - cy) = tan(theta + alpha_0) / tan(theta - alpha_1).
    """
    sx_l, sx_r, sy_t, sy_b = stump_box
    cx = width / 2.0
    cy = height / 2.0

    z_s = cfg.camera_to_stumps_m
    h_s = cfg.stump_height_m
    h_c = cfg.camera_height_m

    alpha_0 = math.atan2(h_c, z_s)
    alpha_1 = math.atan2(h_s - h_c, z_s)

    # Exact ratio constraint:
    # (sy_b - cy) / (sy_t - cy) == tan(theta + alpha_0) / tan(theta - alpha_1)
    # Wait: if sy_t is very close to cy, ratio is sensitive; otherwise it uniquely pins theta AND f!
    # Let's check stability: in our video, sy_t ~ 0.75*H, sy_b ~ 0.81*H, so both are well below cy!
    from scipy.optimize import brentq

    db = sy_b - cy
    dt = sy_t - cy
    target_ratio = db / dt

    def residual(theta: float) -> float:
        return math.tan(theta + alpha_0) / math.tan(theta - alpha_1) - target_ratio

    # Search theta between alpha_1 + 0.02 rad and 0.8 rad (~45 deg)
    lo = alpha_1 + 0.02
    hi = 0.85
    if residual(lo) * residual(hi) < 0:
        pitch_rad = brentq(residual, lo, hi)
        focal_px = db / math.tan(pitch_rad + alpha_0)
    else:
        # Fallback: standard ~24mm equiv smartphone focal length (f ~ 1.35 * width)
        focal_px = 1.35 * width
        pitch_rad = math.atan(db / focal_px) - alpha_0

    # Compute stump width in meters & stump center X in meters
    stump_cx_px = 0.5 * (sx_l + sx_r)
    z_cam_stump = z_s * math.cos(pitch_rad) + (0.5 * h_s - h_c) * math.sin(pitch_rad)
    stump_width_m = (sx_r - sx_l) * z_cam_stump / focal_px
    stump_center_x_m = (stump_cx_px - cx) * z_cam_stump / focal_px
    return focal_px, pitch_rad, stump_width_m, stump_center_x_m


def estimate_hallway_yaw(
    bg: np.ndarray,
    horizon_y_px: float,
    focal_px: float,
    pitch_rad: float,
) -> float:
    """Estimate camera yaw (radians, positive = turned right) from hallway perspective vanishing point."""
    h, w = bg.shape[:2]
    cx = w / 2.0
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, 50, minLineLength=80, maxLineGap=15)
    vp_xs = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            if abs(dy) < 10:
                continue
            ang = abs(math.degrees(math.atan2(dy, dx)))
            if not (12.0 <= ang <= 78.0):
                continue
            t = (horizon_y_px - y1) / dy
            vx = x1 + t * dx
            if w * 0.20 < vx < w * 0.80:
                vp_xs.append(vx)
    if len(vp_xs) < 6:
        return 0.0
    arr = np.array(vp_xs, dtype=np.float64)
    med = float(np.median(arr))
    inliers = arr[np.abs(arr - med) < 60.0]
    if len(inliers) < 5:
        return 0.0
    vp_x = float(np.median(inliers))
    yaw_rad = math.atan2((cx - vp_x) * math.cos(pitch_rad), focal_px)
    # Clamp to physically reasonable setup yaw (+/- 12 deg)
    return float(max(-0.21, min(0.21, yaw_rad)))


def calibrate_video(
    video_path: str,
    out_dir: str,
    cfg: SetupConfig = DEFAULT_CONFIG,
) -> Tuple[CalibrationResult, np.ndarray]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bg, fps = extract_clean_background(video_path)
    h, w = bg.shape[:2]
    stump_box = detect_stumps(bg)
    focal_px, pitch_rad, stump_width_m, stump_center_x_m = solve_camera_geometry(w, h, stump_box, cfg)

    # Horizon line: point at Z -> inf, Y = 0 => v_horizon = cy + f * tan(pitch_rad)
    horizon_y_px = (h / 2.0) + focal_px * math.tan(pitch_rad)
    yaw_rad = estimate_hallway_yaw(bg, horizon_y_px, focal_px, pitch_rad)

    # Recompute stump_center_x_m & stump_width_m accounting for camera yaw
    sx_l, sx_r, _, _ = stump_box
    stump_cx_px = 0.5 * (sx_l + sx_r)
    rx = (stump_cx_px - w / 2.0) / focal_px
    dy_s = 0.5 * cfg.stump_height_m - cfg.camera_height_m
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cyw, syw = math.cos(yaw_rad), math.sin(yaw_rad)
    z_s = cfg.camera_to_stumps_m
    stump_center_x_m = (z_s * (syw + rx * cyw * cp) + rx * dy_s * sp) / (cyw - rx * syw * cp)
    z1_stump = stump_center_x_m * syw + z_s * cyw
    z_cam_stump = z1_stump * cp + dy_s * sp
    stump_width_m = (sx_r - sx_l) * z_cam_stump / (focal_px * max(0.5, cyw))

    cal = CalibrationResult(
        width=w,
        height=h,
        fps=fps,
        stump_x_left=stump_box[0],
        stump_x_right=stump_box[1],
        stump_y_top=stump_box[2],
        stump_y_bottom=stump_box[3],
        focal_px=focal_px,
        cx=w / 2.0,
        cy=h / 2.0,
        pitch_rad=pitch_rad,
        camera_height_m=cfg.camera_height_m,
        camera_to_stumps_m=cfg.camera_to_stumps_m,
        stump_height_m=cfg.stump_height_m,
        stump_width_m=stump_width_m,
        stump_center_x_m=stump_center_x_m,
        horizon_y_px=horizon_y_px,
        yaw_rad=yaw_rad,
    )

    # Save calibration JSON + background image + debug visualization
    (out / "calibration.json").write_text(json.dumps(asdict(cal), indent=2))
    cv2.imwrite(str(out / "background.jpg"), bg)

    vis = bg.copy()
    # Draw stump box
    cv2.rectangle(
        vis,
        (int(cal.stump_x_left), int(cal.stump_y_top)),
        (int(cal.stump_x_right), int(cal.stump_y_bottom)),
        (0, 255, 255),
        3,
    )
    # Draw horizon line
    cv2.line(vis, (0, int(horizon_y_px)), (w, int(horizon_y_px)), (255, 100, 0), 2)
    # Draw distance grid lines on the floor every 1 meter from 1m to 7m
    for z_m in range(1, 8):
        u1, v1, _ = cal.project_3d_to_2d(cal.stump_center_x_m - 0.5, 0.0, float(z_m))
        u2, v2, _ = cal.project_3d_to_2d(cal.stump_center_x_m + 0.5, 0.0, float(z_m))
        if 0 <= v1 < h and 0 <= v2 < h:
            cv2.line(vis, (int(u1), int(v1)), (int(u2), int(v2)), (0, 200, 255), 2)
            cv2.putText(
                vis,
                f"{z_m}m",
                (int(u2) + 8, int(v2) + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 255),
                2,
            )

    info_lines = [
        f"Res: {w}x{h} @ {fps:.2f} fps",
        f"Stumps px: ({cal.stump_x_left:.0f},{cal.stump_y_top:.0f})-({cal.stump_x_right:.0f},{cal.stump_y_bottom:.0f}) h={cal.stump_y_bottom-cal.stump_y_top:.1f}px",
        f"Focal: {focal_px:.1f} px | Pitch: {math.degrees(pitch_rad):.2f} deg | Yaw: {math.degrees(yaw_rad):+.2f} deg",
        f"Stump width est: {stump_width_m*100:.1f} cm | Ball diam @ stumps: {2*cal.apparent_radius_px(cfg.camera_to_stumps_m, cfg.ball_radius_m):.1f} px",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(vis, line, (20, 45 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(vis, line, (20, 45 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imwrite(str(out / "calibration_debug.jpg"), vis)
    return cal, bg


def is_batsman_present(
    video_path: str,
    frame_idx: int,
    bg: np.ndarray,
    cal: CalibrationResult,
    threshold_frac: float = 0.06,
) -> bool:
    """Check whether a batsman is standing in the crease ROI around/above the stumps at frame_idx."""
    h, w = bg.shape[:2]
    sh = max(40.0, cal.stump_y_bottom - cal.stump_y_top)
    x0 = max(0, int(cal.stump_x_left - 1.5 * sh))
    x1 = min(w, int(cal.stump_x_right + 1.5 * sh))
    y0 = max(0, int(cal.stump_y_top - 2.5 * sh))
    y1 = min(h, int(cal.stump_y_bottom))
    if x1 <= x0 or y1 <= y0:
        return True

    try:
        raw = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-ss", f"{max(0, frame_idx) / cal.fps:.4f}",
                "-i", video_path,
                "-frames:v", "1",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-",
            ]
        )
        if len(raw) < w * h * 3:
            return True
        frame = ensure_portrait(np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)))
    except Exception:
        return True

    diff = cv2.absdiff(frame[y0:y1, x0:x1], bg[y0:y1, x0:x1])
    max_d = cv2.max(diff[:, :, 0], cv2.max(diff[:, :, 1], diff[:, :, 2]))
    changed_frac = float(np.mean(max_d > 28))
    return changed_frac >= threshold_frac


def refine_yaw_from_calibration_balls(
    video_path: str,
    bg: np.ndarray,
    cal: CalibrationResult,
    deliveries: list,
    cfg: SetupConfig,
    out_dir: str,
) -> Tuple[CalibrationResult, int]:
    """Auto-detect 1-2 leading no-batsman deliveries and lock camera yaw assuming straight, zero-spin balls.

    Returns (updated_cal, num_calibration_balls_used). If no leading no-batsman balls exist,
    returns (cal, 0) unchanged.
    """
    from scipy.optimize import minimize_scalar
    from physics import fit_3d_trajectory

    cal_balls = []
    for d in deliveries[:2]:
        if is_batsman_present(video_path, d.start_frame, bg, cal):
            break
        cal_balls.append(d)

    if not cal_balls:
        return cal, 0

    # Verify each calibration ball produces a clean 3D trajectory
    usable = []
    for d in cal_balls:
        tr = fit_3d_trajectory(d, cal, cfg, batter_hand="RHB", audio=None)
        if tr is not None and tr.reproj_err_px < 22.0 and len(tr.curve) >= 5:
            usable.append(d)
    if not usable:
        return cal, 0

    def _straightness_loss(yaw_try: float) -> float:
        c_try = cal.with_yaw(yaw_try)
        loss = 0.0
        for d in usable:
            tr = fit_3d_trajectory(d, c_try, cfg, batter_hand="RHB", audio=None)
            if tr is None:
                return 1e6
            # Assume straight, zero-spin ball: dX/dZ == 0 across release -> bounce -> stumps
            p0 = tr.curve[0]
            if tr.bounce_point is not None and tr.bounce_point.z > p0.z + 0.5:
                slope_pre = (tr.bounce_point.x - p0.x) / (tr.bounce_point.z - p0.z)
                dz_post = max(0.5, c_try.camera_to_stumps_m - tr.bounce_point.z)
                x_stump_abs = c_try.stump_center_x_m + tr.stump_x_m
                slope_post = (x_stump_abs - tr.bounce_point.x) / dz_post
                loss += slope_pre * slope_pre + slope_post * slope_post
            else:
                x_stump_abs = c_try.stump_center_x_m + tr.stump_x_m
                dz = max(1.0, c_try.camera_to_stumps_m - p0.z)
                slope = (x_stump_abs - p0.x) / dz
                loss += 2.0 * slope * slope
        return loss / len(usable)

    lo = max(-0.21, cal.yaw_rad - 0.14)
    hi = min(0.21, cal.yaw_rad + 0.14)
    res = minimize_scalar(_straightness_loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    if not res.success:
        return cal, 0

    new_cal = cal.with_yaw(float(res.x))
    (Path(out_dir) / "calibration.json").write_text(json.dumps(asdict(new_cal), indent=2))
    return new_cal, len(usable)


if __name__ == "__main__":
    cal, _ = calibrate_video("samples/sample_hallway.mp4", "output")
    print(json.dumps(asdict(cal), indent=2))
