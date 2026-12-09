"""Monocular 3D trajectory fitting and stump-plane projection for indoor cricket."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from audio_edge import UltraEdgeResult, analyze_ultraedge
from calibrate import CalibrationResult
from config import DEFAULT_CONFIG, SetupConfig
from tracker import BallDetection, DeliveryTrack


@dataclass
class Point3D:
    t: float
    x: float
    y: float
    z: float
    u: float
    v: float
    phase: str  # "tracked_pre", "tracked_post", "predicted"


@dataclass
class LBWDecision:
    batter_hand: str           # "RHB" or "LHB"
    ultraedge: str             # "BAT HIT", "NO BAT (PAD)", "NO CONTACT"
    ultraedge_status: str      # "OUT" (no bat -> red), "NOT_OUT" (bat hit/no contact -> green)
    pitching: str              # "IN LINE", "OUTSIDE OFF", "OUTSIDE LEG", "FULL TOSS"
    pitching_status: str       # "OUT" (legal/red), "NOT_OUT" (green)
    impact: str                # "IN LINE", "UMPIRE'S CALL", "OUTSIDE OFF", "OUTSIDE LEG"
    impact_status: str         # "OUT" (red), "UMPIRES_CALL" (amber), "NOT_OUT" (green)
    wickets: str               # "HITTING", "UMPIRE'S CALL", "MISSING"
    wickets_status: str        # "OUT" (red), "UMPIRES_CALL" (amber), "NOT_OUT" (green)
    decision: str              # "OUT", "UMPIRE'S CALL", "NOT OUT"
    reason: str                # Short human-readable explanation


@dataclass
class TrajectoryResult:
    delivery_id: int
    verdict: str               # "HITTING", "CLIPPING", "MISSING"
    verdict_detail: str        # e.g. "Hitting middle/off", "Missing over the top", etc.
    confidence: str            # "high", "medium", "low"
    speed_kmh: float
    pitch_z_m: Optional[float] # Distance from camera where it bounced (m)
    pitch_x_m: Optional[float] # Lateral offset from stump center at bounce (m)
    impact_z_m: float          # Distance from camera at impact/last tracked point (m)
    impact_x_m: float          # Lateral offset from stump center at impact (m)
    stump_x_m: float           # Predicted X at stumps (relative to stump center, m)
    stump_y_m: float           # Predicted Y at stumps (height above floor, m)
    stump_u_px: float          # Predicted U pixel at stumps
    stump_v_px: float          # Predicted V pixel at stumps
    reproj_err_px: float       # Mean 2D reprojection error on tracked points
    lbw: Optional[LBWDecision] = None
    ultraedge: Optional[UltraEdgeResult] = None
    bounce_point: Optional[Point3D] = None
    impact_point: Optional[Point3D] = None
    curve: List[Point3D] = field(default_factory=list)


def _eval_parabola(params: np.ndarray, dt: np.ndarray, g: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, z0, vx, vy, vz = params
    x = x0 + vx * dt
    y = y0 + vy * dt - 0.5 * g * dt * dt
    z = z0 + vz * dt
    return x, y, z


def _project_vec(cal: CalibrationResult, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = x
    dy = y - cal.camera_height_m
    dz = z
    cyw = math.cos(cal.yaw_rad)
    syw = math.sin(cal.yaw_rad)
    x1 = dx * cyw - dz * syw
    z1 = dx * syw + dz * cyw
    ct = math.cos(cal.pitch_rad)
    st = math.sin(cal.pitch_rad)
    xc = x1
    zc = z1 * ct + dy * st
    yc = -dy * ct + z1 * st
    zc_safe = np.maximum(zc, 0.05)
    u = cal.cx + cal.focal_px * (xc / zc_safe)
    v = cal.cy + cal.focal_px * (yc / zc_safe)
    return u, v, zc_safe


def _unproject_at_z(cal: CalibrationResult, u: float, v: float, z: float) -> Tuple[float, float]:
    """Given pixel (u, v) and world Z, solve world (X, Y) accounting for pitch and yaw."""
    rx = (u - cal.cx) / cal.focal_px
    ry = (v - cal.cy) / cal.focal_px
    ct = math.cos(cal.pitch_rad)
    st = math.sin(cal.pitch_rad)
    cyw = math.cos(cal.yaw_rad)
    syw = math.sin(cal.yaw_rad)
    z1_unit = ry * st + ct
    denom = -rx * syw + z1_unit * cyw
    s = z / (denom if abs(denom) > 1e-6 else 1e-6)
    x = (rx * cyw + z1_unit * syw) * s
    y = cal.camera_height_m + (-ry * ct + st) * s
    return x, y


def evaluate_lbw(
    pitch_x_m: Optional[float],
    pitch_z_m: Optional[float],
    impact_x_m: float,
    impact_z_m: float,
    stump_x_m: float,
    stump_y_m: float,
    cal: CalibrationResult,
    cfg: SetupConfig,
    batter_hand: str = "RHB",
    ultraedge: Optional[UltraEdgeResult] = None,
) -> LBWDecision:
    """Evaluate Law 36 LBW (UltraEdge Bat/Pad, Pitching, Impact, Wickets).

    Coordinate convention (bowler's end camera looking at batsman):
      - For RHB (right-handed batsman): -X (left in image) = OFF side, +X (right in image) = LEG side.
      - For LHB (left-handed batsman):  +X (right in image) = OFF side, -X (left in image) = LEG side.
    We normalize `side_x` so negative = OFF side and positive = LEG side.
    """
    hand = batter_hand.upper()
    sign = 1.0 if hand == "RHB" else -1.0
    half_w = cal.stump_width_m / 2.0
    r_ball = cfg.ball_radius_m

    # 0. ULTRAEDGE (BAT vs PAD/LEG) + no-contact check if ball passed batter all the way to stumps
    if impact_z_m >= cal.camera_to_stumps_m - 0.15:
        ue_label = "NO CONTACT"
        ue_status = "NOT_OUT"
    elif ultraedge is None:
        ue_label = "NO AUDIO"
        ue_status = "OUT"
    elif ultraedge.contact_type == "BAT HIT":
        ue_label = "BAT HIT"
        ue_status = "NOT_OUT"
    elif ultraedge.contact_type == "NO CONTACT":
        ue_label = "NO CONTACT"
        ue_status = "NOT_OUT"
    else:
        ue_label = "NO BAT (PAD)"
        ue_status = "OUT"

    # 1. PITCHING (only if ball bounced before impact)
    if pitch_x_m is None or (pitch_z_m is not None and pitch_z_m >= impact_z_m + 0.05):
        pitching = "FULL TOSS"
        pitching_status = "OUT"
    else:
        p_side = pitch_x_m * sign
        if p_side > half_w:
            pitching = "OUTSIDE LEG"
            pitching_status = "NOT_OUT"
        elif p_side < -half_w:
            pitching = "OUTSIDE OFF"
            pitching_status = "OUT"
        else:
            pitching = "IN LINE"
            pitching_status = "OUT"

    # 2. IMPACT (lateral line at impact point)
    i_side = impact_x_m * sign
    if abs(i_side) <= half_w:
        impact = "IN LINE"
        impact_status = "OUT"
    elif abs(i_side) <= half_w + r_ball:
        impact = "UMPIRE'S CALL"
        impact_status = "UMPIRES_CALL"
    elif i_side < 0:
        impact = "OUTSIDE OFF"
        impact_status = "NOT_OUT"
    else:
        impact = "OUTSIDE LEG"
        impact_status = "NOT_OUT"

    # 3. WICKETS (projected crossing at stump plane Z = Z_stumps)
    dx_out = max(0.0, abs(stump_x_m) - half_w)
    dy_out = max(0.0, stump_y_m - cal.stump_height_m)
    dist_out = math.hypot(dx_out, dy_out)

    if dist_out <= 0.0:
        wickets = "HITTING"
        wickets_status = "OUT"
    elif dist_out <= r_ball:
        wickets = "UMPIRE'S CALL"
        wickets_status = "UMPIRES_CALL"
    else:
        wickets = "MISSING"
        wickets_status = "NOT_OUT"

    # 4. COMBINED LBW DECISION (Bat-first / No-contact immediately overrides to NOT OUT!)
    if ue_label == "BAT HIT":
        decision = "NOT OUT"
        reason = "Bat hit detected (UltraEdge)"
    elif ue_label == "NO CONTACT":
        decision = "NOT OUT"
        reason = "No pad/leg contact"
    else:
        statuses = [pitching_status, impact_status, wickets_status]
        if "NOT_OUT" in statuses:
            decision = "NOT OUT"
            fails = []
            if pitching_status == "NOT_OUT":
                fails.append("pitched outside leg")
            if impact_status == "NOT_OUT":
                fails.append(f"impact {impact.lower()}")
            if wickets_status == "NOT_OUT":
                fails.append("missing wickets")
            reason = ", ".join(fails).capitalize()
        elif "UMPIRES_CALL" in statuses:
            decision = "UMPIRE'S CALL"
            u_parts = []
            if impact_status == "UMPIRES_CALL":
                u_parts.append("impact")
            if wickets_status == "UMPIRES_CALL":
                u_parts.append("wickets")
            reason = "Marginal on " + " & ".join(u_parts)
        else:
            decision = "OUT"
            reason = "No bat + three reds! LBW OUT"

    return LBWDecision(
        batter_hand=hand,
        ultraedge=ue_label,
        ultraedge_status=ue_status,
        pitching=pitching,
        pitching_status=pitching_status,
        impact=impact,
        impact_status=impact_status,
        wickets=wickets,
        wickets_status=wickets_status,
        decision=decision,
        reason=reason,
    )


def fit_3d_trajectory(
    delivery: DeliveryTrack,
    cal: CalibrationResult,
    cfg: SetupConfig = DEFAULT_CONFIG,
    batter_hand: str = "RHB",
    audio: Optional[np.ndarray] = None,
    audio_sr: int = 48000,
) -> Optional[TrajectoryResult]:
    """Fit 3D physics trajectory up to impact_idx and project to stump plane Z = Z_stumps."""
    dets = delivery.detections
    if not dets:
        return None

    imp_idx = delivery.impact_idx if delivery.impact_idx is not None else (len(dets) - 1)
    used_dets = dets[: imp_idx + 1]
    if len(used_dets) < 5:
        return None

    g = cfg.gravity_mps2
    r_ball = cfg.ball_radius_m
    z_stumps = cal.camera_to_stumps_m

    # Determine if bounce occurred strictly before impact
    b_idx = delivery.bounce_idx
    if b_idx is not None and b_idx >= len(used_dets):
        b_idx = None

    pre_dets = used_dets[: b_idx + 1] if (b_idx is not None and b_idx >= 4) else used_dets
    post_dets = used_dets[b_idx:] if (b_idx is not None and b_idx >= 4) else []

    # If the tracker briefly locked onto a glossy floor reflection right at b_idx
    # (evident by a >45px upward snap-back in 1 frame), exclude the reflection frames
    # from the pre-bounce anchor and start post_dets after the snap-back.
    if b_idx is not None and b_idx >= 4 and len(post_dets) >= 2:
        snap_offset = None
        for k in range(1, min(len(post_dets), 5)):
            dv_k = (post_dets[k].v - post_dets[k - 1].v) / max(1, post_dets[k].frame_idx - post_dets[k - 1].frame_idx)
            if dv_k < -45.0:
                snap_offset = k
                break
        if snap_offset is not None:
            # Trim trailing reflection frames (where v jumped below stump base) from pre_dets
            while len(pre_dets) > 5 and pre_dets[-1].v > cal.stump_y_bottom + 25.0:
                pre_dets = pre_dets[:-1]
            post_dets = post_dets[snap_offset:]

    # --- 1. Fit pre-bounce 3D parabola ---
    t0 = pre_dets[0].time_s
    dt_pre = np.array([d.time_s - t0 for d in pre_dets], dtype=float)
    u_pre = np.array([d.u for d in pre_dets], dtype=float)
    v_pre = np.array([d.v for d in pre_dets], dtype=float)
    r_pre = np.array([d.r_perp for d in pre_dets], dtype=float)

    # Initial guess from apparent radius
    z0_init = float(np.clip(cal.focal_px * r_ball / max(r_pre[0], 5.0), 0.6, 3.8))
    zend_init = float(np.clip(cal.focal_px * r_ball / max(r_pre[-1], 5.0), z0_init + 0.8, z_stumps - 0.1))
    dur_pre = max(dt_pre[-1], 0.05)
    vz_init = (zend_init - z0_init) / dur_pre

    x0_init, y0_init = _unproject_at_z(cal, u_pre[0], v_pre[0], z0_init)
    xend_init, yend_init = _unproject_at_z(cal, u_pre[-1], v_pre[-1], zend_init)
    if b_idx is not None and b_idx >= 4:
        yend_init = r_ball
    vx_init = (xend_init - x0_init) / dur_pre
    vy_init = (yend_init - y0_init + 0.5 * g * dur_pre * dur_pre) / dur_pre

    p0 = np.array([x0_init, y0_init, z0_init, vx_init, vy_init, vz_init], dtype=float)
    lb = np.array([-2.0, 0.0, 0.25, -6.0, -15.0, 2.0])
    ub = np.array([2.0, 3.0, 5.5, 6.0, 12.0, 30.0])
    p0 = np.clip(p0, lb + 1e-3, ub - 1e-3)

    has_bounce_anchor = (b_idx is not None and b_idx >= 4)

    def pre_residuals(p: np.ndarray) -> np.ndarray:
        x, y, z = _eval_parabola(p, dt_pre, g)
        up, vp, zc = _project_vec(cal, x, y, z)
        rp = cal.focal_px * r_ball / zc
        res_u = (up - u_pre) / 3.0
        res_v = (vp - v_pre) / 3.0
        res_r = (rp - r_pre) / 5.0
        out = [res_u, res_v, res_r]
        if has_bounce_anchor:
            # At the detected bounce frame, ball center should be near floor (Y = r_ball)
            out.append(np.array([(y[-1] - r_ball) / 0.04]))
        return np.concatenate(out)

    sol_pre = least_squares(pre_residuals, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0)
    p_pre = sol_pre.x

    # Compute exact continuous bounce time t_bounce (when Y(dt) == r_ball going downward)
    x0, y0, z0, vx, vy, vz = p_pre
    # -0.5*g*dt^2 + vy*dt + (y0 - r_ball) = 0
    disc = vy * vy + 2.0 * g * (y0 - r_ball)
    dt_bounce_exact = None
    if disc >= 0:
        t_root = (vy + math.sqrt(disc)) / g  # positive downward crossing
        if t_root > 0:
            dt_bounce_exact = t_root

    # Build trajectory segments
    bounce_pt: Optional[Point3D] = None
    pitch_z_m: Optional[float] = None
    pitch_x_m: Optional[float] = None
    post_params = None  # (xb, yb, zb, vpx, vpy, vpz, t_b_abs)
    confidence = "high"

    if dt_bounce_exact is not None:
        z_at_bounce = z0 + vz * dt_bounce_exact
        if has_bounce_anchor or z_at_bounce < z_stumps:
            xb = x0 + vx * dt_bounce_exact
            yb = r_ball
            zb = z_at_bounce
            t_b_abs = t0 + dt_bounce_exact
            ub_px, vb_px, _ = cal.project_3d_to_2d(xb, yb, zb)
            bounce_pt = Point3D(t_b_abs, xb, yb, zb, ub_px, vb_px, "bounce")
            pitch_z_m = zb
            pitch_x_m = xb - cal.stump_center_x_m

            vy_in = vy - g * dt_bounce_exact  # negative (downward)
            vpx_prior = vx * 0.92
            vpy_prior = max(0.5, abs(vy_in) * cfg.default_restitution_y)
            vpz_prior = max(1.5, vz * cfg.default_restitution_z)

            # Fit post-bounce velocity if we have >= 3 post-bounce points strictly after bounce
            post_only = [d for d in post_dets if d.time_s > t_b_abs + 0.005]
            if len(post_only) >= 3:
                dt_post = np.array([d.time_s - t_b_abs for d in post_only], dtype=float)
                u_post = np.array([d.u for d in post_only], dtype=float)
                v_post = np.array([d.v for d in post_only], dtype=float)

                def post_residuals(vp: np.ndarray) -> np.ndarray:
                    vpx, vpy, vpz = vp
                    xp = xb + vpx * dt_post
                    yp = yb + vpy * dt_post - 0.5 * g * dt_post * dt_post
                    zp = zb + vpz * dt_post
                    up, vp_px, _ = _project_vec(cal, xp, yp, zp)
                    # Mild regularization on vpz so monocular depth doesn't drift over short post-bounce window
                    reg_vz = (vpz - vpz_prior) / max(1.5, 0.20 * vpz_prior)
                    return np.concatenate([
                        (up - u_post) / 2.5,
                        (vp_px - v_post) / 2.5,
                        np.array([reg_vz]),
                    ])

                vp0 = np.array([vpx_prior, vpy_prior, vpz_prior], dtype=float)
                # Physically realistic hardwood-floor bounce bounds:
                # Forward velocity retains 72%..98% of pre-bounce vz; vertical bounce retains 40%..95% of |vy_in|.
                vp_lb = np.array([-6.0, max(0.3, 0.40 * abs(vy_in)), max(1.5, 0.72 * vz)])
                vp_ub = np.array([6.0, max(1.0, 0.95 * abs(vy_in)), max(2.0, 0.98 * vz)])
                sol_post = least_squares(
                    post_residuals, np.clip(vp0, vp_lb + 1e-3, vp_ub - 1e-3),
                    bounds=(vp_lb, vp_ub), loss="soft_l1", f_scale=2.0
                )
                vpx, vpy, vpz = sol_post.x
                confidence = "high" if len(post_only) >= 5 else "medium"
            else:
                vpx, vpy, vpz = vpx_prior, vpy_prior, vpz_prior
                confidence = "low (short post-bounce)"

            post_params = (xb, yb, zb, vpx, vpy, vpz, t_b_abs)

    # --- 2. Evaluate impact point & stump-plane crossing ---
    t_imp = used_dets[-1].time_s

    def eval_at_time(t_abs: float) -> Tuple[float, float, float]:
        if post_params is not None and t_abs >= post_params[6]:
            xb, yb, zb, vpx, vpy, vpz, tb = post_params
            dt = t_abs - tb
            return (xb + vpx * dt, yb + vpy * dt - 0.5 * g * dt * dt, zb + vpz * dt)
        dt = t_abs - t0
        return (x0 + vx * dt, y0 + vy * dt - 0.5 * g * dt * dt, z0 + vz * dt)

    xi, yi, zi = eval_at_time(t_imp)
    ui, vi, _ = cal.project_3d_to_2d(xi, yi, zi)
    impact_pt = Point3D(t_imp, xi, yi, zi, ui, vi, "impact")

    # Find time t_stump when Z(t) == z_stumps
    if post_params is not None and post_params[2] < z_stumps:
        xb, yb, zb, vpx, vpy, vpz, tb = post_params
        t_stump = tb + (z_stumps - zb) / max(vpz, 0.5)
    else:
        t_stump = t0 + (z_stumps - z0) / max(vz, 0.5)

    t_stump = max(t_stump, t0 + 0.05)
    xs, ys, zs = eval_at_time(t_stump)
    # Clamp Y >= r_ball if it would have bounced a second time before reaching stumps
    if ys < r_ball:
        ys = r_ball
    us, vs, _ = cal.project_3d_to_2d(xs, ys, z_stumps)

    # --- 3. Verdict at stumps ---
    rel_x = xs - cal.stump_center_x_m
    half_w = cal.stump_width_m / 2.0
    dx_out = max(0.0, abs(rel_x) - half_w)
    dy_out = max(0.0, ys - cal.stump_height_m)
    dist_out = math.hypot(dx_out, dy_out)

    if dist_out <= 0.0:
        verdict = "HITTING"
        if abs(rel_x) < half_w * 0.35:
            stump_name = "middle stump"
        elif rel_x < 0:
            stump_name = "off/left stump"
        else:
            stump_name = "leg/right stump"
        verdict_detail = f"Hitting {stump_name} (h={ys*100:.0f}cm)"
    elif dist_out <= r_ball:
        verdict = "CLIPPING"
        verdict_detail = f"Umpire's call — clipping by {(r_ball - dist_out)*100:.1f}cm"
    else:
        verdict = "MISSING"
        reasons = []
        if dy_out > r_ball:
            reasons.append(f"over top by {dy_out*100:.0f}cm")
        if dx_out > r_ball:
            side = "left" if rel_x < 0 else "right"
            reasons.append(f"wide {side} by {dx_out*100:.0f}cm")
        verdict_detail = "Missing " + " & ".join(reasons)

    # --- 4. Reprojection error & speed ---
    errs = []
    for d in used_dets:
        x_d, y_d, z_d = eval_at_time(d.time_s)
        u_d, v_d, _ = cal.project_3d_to_2d(x_d, y_d, z_d)
        errs.append(math.hypot(u_d - d.u, v_d - d.v))
    mean_err = float(np.mean(errs)) if errs else 0.0

    speed_mps = math.sqrt(vx * vx + vy * vy + vz * vz)
    speed_kmh = speed_mps * 3.6

    # --- 5. Sample dense 3D/2D curve from t0 to t_stump ---
    n_samples = 80
    t_grid = np.linspace(t0, max(t_stump, t_imp), n_samples)
    curve: List[Point3D] = []
    for t_val in t_grid:
        xc, yc, zc = eval_at_time(float(t_val))
        if yc < r_ball:
            yc = r_ball
        uc, vc, _ = cal.project_3d_to_2d(xc, yc, zc)
        if t_val <= t_imp:
            phase = "tracked_post" if (bounce_pt is not None and t_val >= bounce_pt.t) else "tracked_pre"
        else:
            phase = "predicted"
        curve.append(Point3D(float(t_val), xc, yc, zc, uc, vc, phase))

    impact_x_m = xi - cal.stump_center_x_m
    ue_res = (
        analyze_ultraedge(
            audio=audio,
            sr=audio_sr,
            impact_time_s=t_imp,
            impact_z_m=zi,
            bounce_time_s=bounce_pt.t if bounce_pt is not None else None,
            impact_reason=delivery.impact_reason,
        )
        if audio is not None
        else None
    )

    # Kinematic bat-vs-pad check: soft legs/pads absorb energy (dead drop or trickle),
    # whereas a wooden bat produces a sharp, sustained lateral or upward rebound.
    if (
        ue_res is not None
        and not ue_res.bat_detected
        and delivery.impact_reason == "deflection"
        and imp_idx >= 2
        and imp_idx + 4 < len(dets)
    ):
        dt_pre_k = max(1, dets[imp_idx].frame_idx - dets[imp_idx - 2].frame_idx)
        du_pre_k = (dets[imp_idx].u - dets[imp_idx - 2].u) / dt_pre_k
        dv_pre_k = (dets[imp_idx].v - dets[imp_idx - 2].v) / dt_pre_k

        post_end = min(len(dets) - 1, imp_idx + 5)
        dt_post_k = max(1, dets[post_end].frame_idx - dets[imp_idx + 1].frame_idx)
        if dt_post_k <= 10:
            du_post_k = (dets[post_end].u - dets[imp_idx + 1].u) / dt_post_k
            dv_post_k = (dets[post_end].v - dets[imp_idx + 1].v) / dt_post_k
            d_du = abs(du_post_k - du_pre_k)
            d_spd = math.hypot(du_post_k - du_pre_k, dv_post_k - dv_pre_k)
            if (d_du >= 6.5 and abs(du_post_k) >= 5.5) or (dv_post_k <= -6.0 and d_spd >= 10.0):
                ue_res.bat_detected = True
                ue_res.contact_type = "BAT HIT"
    lbw_dec = evaluate_lbw(
        pitch_x_m=pitch_x_m,
        pitch_z_m=pitch_z_m,
        impact_x_m=impact_x_m,
        impact_z_m=zi,
        stump_x_m=rel_x,
        stump_y_m=ys,
        cal=cal,
        cfg=cfg,
        batter_hand=batter_hand,
        ultraedge=ue_res,
    )

    return TrajectoryResult(
        delivery_id=delivery.delivery_id,
        verdict=verdict,
        verdict_detail=verdict_detail,
        confidence=confidence,
        speed_kmh=speed_kmh,
        pitch_z_m=pitch_z_m,
        pitch_x_m=pitch_x_m,
        impact_z_m=zi,
        impact_x_m=impact_x_m,
        stump_x_m=rel_x,
        stump_y_m=ys,
        stump_u_px=us,
        stump_v_px=vs,
        reproj_err_px=mean_err,
        lbw=lbw_dec,
        ultraedge=ue_res,
        bounce_point=bounce_pt,
        impact_point=impact_pt,
        curve=curve,
    )


if __name__ == "__main__":
    cal = CalibrationResult(**json.loads(Path("output/calibration.json").read_text()))
    raw_tracks = json.loads(Path("output/tracks.json").read_text())
    results = []
    for rt in raw_tracks:
        dets = [BallDetection(**d) for d in rt["detections"]]
        trk = DeliveryTrack(
            delivery_id=rt["delivery_id"],
            start_frame=rt["start_frame"],
            end_frame=rt["end_frame"],
            detections=dets,
            bounce_idx=rt["bounce_idx"],
            impact_idx=rt["impact_idx"],
            impact_reason=rt["impact_reason"],
        )
        res = fit_3d_trajectory(trk, cal)
        if res is not None:
            results.append(res)
            print(
                f"Delivery #{res.delivery_id}: {res.verdict:8s} | {res.verdict_detail} | "
                f"speed={res.speed_kmh:.1f} km/h | pitch_z={res.pitch_z_m or -1:.2f}m | "
                f"err={res.reproj_err_px:.1f}px | conf={res.confidence}"
            )
    Path("output/trajectories.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
