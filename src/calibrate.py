"""Scene calibration: static background extraction, neon-green stump detection, and camera geometry."""

import json
import math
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

    def project_3d_to_2d(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """Project world (X right, Y up from floor, Z forward) to (u, v, z_cam)."""
        dx = x
        dy = y - self.camera_height_m
        dz = z
        ct = math.cos(self.pitch_rad)
        st = math.sin(self.pitch_rad)
        xc = dx
        zc = dz * ct + dy * st
        yc = -dy * ct + dz * st
        if zc <= 1e-4:
            return (float("nan"), float("nan"), zc)
        u = self.cx + self.focal_px * (xc / zc)
        v = self.cy + self.focal_px * (yc / zc)
        return (u, v, zc)

    def floor_point_from_pixel(self, u: float, v: float, y_world: float = 0.0) -> Tuple[float, float, float]:
        """Intersect camera ray through (u, v) with horizontal plane Y = y_world."""
        # Ray in camera coords: (xc, yc, zc) = ((u-cx)/f, (v-cy)/f, 1)
        rx = (u - self.cx) / self.focal_px
        ry = (v - self.cy) / self.focal_px
        rz = 1.0
        # Rotate camera -> world:
        # dy = -yc*ct + zc*st
        # dz =  yc*st + zc*ct
        ct = math.cos(self.pitch_rad)
        st = math.sin(self.pitch_rad)
        dy_dir = -ry * ct + rz * st
        dz_dir = ry * st + rz * ct
        dx_dir = rx
        if abs(dy_dir) < 1e-6:
            return (float("nan"), y_world, float("nan"))
        t = (y_world - self.camera_height_m) / dy_dir
        return (t * dx_dir, y_world, t * dz_dir)

    def apparent_radius_px(self, z: float, radius_m: float, y: float = 0.0) -> float:
        """Expected apparent pixel radius of a sphere of radius_m at (0, y, z)."""
        dy = y - self.camera_height_m
        zc = z * math.cos(self.pitch_rad) + dy * math.sin(self.pitch_rad)
        if zc <= 1e-4:
            return float("nan")
        return self.focal_px * radius_m / zc


def ensure_portrait(frame: np.ndarray) -> np.ndarray:
    """Ensure frame is portrait (height > width)."""
    h, w = frame.shape[:2]
    if w > h:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    return frame


def extract_clean_background(video_path: str, sample_count: int = 25) -> Tuple[np.ndarray, float]:
    """Compute a clean static background frame (picking unobstructed early frames + median)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Sample frames across the entire video to find moments when stumps are unobstructed
    candidate_indices = np.linspace(0, max(0, total_frames - 1), max(sample_count, 35), dtype=int)
    frames = []
    green_scores = []
    for idx in candidate_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = ensure_portrait(frame)
        h, w = frame.shape[:2]
        roi = frame[int(h * 0.65):int(h * 0.88), int(w * 0.35):int(w * 0.65)]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([35, 90, 70]), np.array([85, 255, 255]))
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
    """Auto-detect the neon-green stumps bounding box in full-res portrait coordinates."""
    h, w = bg.shape[:2]
    y0, y1 = int(h * 0.60), int(h * 0.90)
    x0, x1 = int(w * 0.30), int(w * 0.70)
    roi = bg[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Neon green poles
    green_mask = cv2.inRange(hsv, np.array([35, 90, 70]), np.array([85, 255, 255]))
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
        raise RuntimeError("Could not auto-detect neon-green stumps in background frame.")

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
        f"Focal: {focal_px:.1f} px | Pitch: {math.degrees(pitch_rad):.2f} deg",
        f"Stump width est: {stump_width_m*100:.1f} cm | Ball diam @ stumps: {2*cal.apparent_radius_px(cfg.camera_to_stumps_m, cfg.ball_radius_m):.1f} px",
    ]
    for i, line in enumerate(info_lines):
        cv2.putText(vis, line, (20, 45 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(vis, line, (20, 45 + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imwrite(str(out / "calibration_debug.jpg"), vis)
    return cal, bg


if __name__ == "__main__":
    cal, _ = calibrate_video("samples/sample_hallway.mp4", "output")
    print(json.dumps(asdict(cal), indent=2))
