"""End-to-end LBW ball-tracking & Hawk-Eye trajectory projection pipeline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from dataclasses import asdict
from pathlib import Path

import cv2

from audio_edge import load_mono_audio
from calibrate import CalibrationResult, calibrate_video, refine_yaw_from_calibration_balls
from config import DEFAULT_CONFIG, SetupConfig
from make_viewer import build_viewer
from physics import fit_3d_trajectory
from render import render_delivery_replay
from tracker import BallDetection, DeliveryTrack, detect_bounce_and_impact, save_tracks, scan_and_track_deliveries


def main() -> None:
    parser = argparse.ArgumentParser(description="Indoor Cricket LBW Ball Tracker & Projector")
    parser.add_argument("video", help="Path to input video (MP4)")
    parser.add_argument("--out", default="output", help="Output directory")
    parser.add_argument("--distance-ft", type=float, default=23.0, help="Camera to stumps distance (feet)")
    parser.add_argument("--stump-in", type=float, default=31.0, help="Stump height (inches)")
    parser.add_argument("--batter", choices=["rhb", "lhb"], default="rhb", help="Batsman handedness (rhb or lhb)")
    parser.add_argument("--skip-scan", action="store_true", help="Reuse existing calibration.json and tracks.json")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SetupConfig(
        camera_to_stumps_m=args.distance_ft * 0.3048,
        stump_height_m=args.stump_in * 0.0254,
    )

    if args.skip_scan and (out_dir / "calibration.json").exists() and (out_dir / "tracks.json").exists():
        cal = CalibrationResult(**json.loads((out_dir / "calibration.json").read_text()))
        bg = cv2.imread(str(out_dir / "background.jpg")) if (out_dir / "background.jpg").exists() else None
        raw_tracks = json.loads((out_dir / "tracks.json").read_text())
        deliveries = [
            DeliveryTrack(
                delivery_id=rt["delivery_id"],
                start_frame=rt["start_frame"],
                end_frame=rt["end_frame"],
                detections=[BallDetection(**d) for d in rt["detections"]],
                bounce_idx=rt["bounce_idx"],
                impact_idx=rt["impact_idx"],
                impact_reason=rt["impact_reason"],
            )
            for rt in raw_tracks
        ]
        for d in deliveries:
            detect_bounce_and_impact(d, cal)
    else:
        print("[1/3] Calibrating scene and detecting stumps...")
        cal, bg = calibrate_video(args.video, str(out_dir), cfg)
        print(
            f"      Stumps detected: h={cal.stump_y_bottom - cal.stump_y_top:.1f}px, "
            f"f={cal.focal_px:.1f}px, yaw={math.degrees(cal.yaw_rad):+.2f}deg"
        )

        print("[2/3] Scanning video and tracking deliveries...")
        deliveries = scan_and_track_deliveries(args.video, bg, cal)
        save_tracks(deliveries, str(out_dir / "tracks.json"))
        print(f"      Found {len(deliveries)} deliveries.")

    # Optional auto-calibration from 1-2 leading straight, no-batsman deliveries
    if bg is not None and deliveries:
        old_yaw = cal.yaw_rad
        cal, n_cal = refine_yaw_from_calibration_balls(args.video, bg, cal, deliveries, cfg, str(out_dir))
        if n_cal > 0:
            print(
                f"      Auto-calibrated from {n_cal} straight no-batsman delivery(ies): "
                f"yaw {math.degrees(old_yaw):+.2f}deg -> {math.degrees(cal.yaw_rad):+.2f}deg "
                f"(stump_x={cal.stump_center_x_m*100:+.1f}cm)"
            )
            deliveries = deliveries[n_cal:]

    print("[3/3] Extracting UltraEdge audio, fitting 3D trajectories, and rendering DRS replays...")
    audio = load_mono_audio(args.video, sr=48000)
    trajectories = []
    render_jobs = []
    valid_id = 0
    for d in deliveries:
        traj = fit_3d_trajectory(d, cal, cfg, batter_hand=args.batter.upper(), audio=audio, audio_sr=48000)
        if traj is None or traj.reproj_err_px > 35.0:
            continue
        valid_id += 1
        d.delivery_id = valid_id
        traj.delivery_id = valid_id
        trajectories.append(traj)
        mp4_path = str(out_dir / f"delivery_{d.delivery_id:02d}_hawkeye.mp4")
        png_path = str(out_dir / f"delivery_{d.delivery_id:02d}_summary.png")
        render_jobs.append((d, traj, mp4_path, png_path))

    if render_jobs:
        max_workers = min(4, len(render_jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(render_delivery_replay, args.video, cal, d, traj, mp4_p, png_p)
                for (d, traj, mp4_p, png_p) in render_jobs
            ]
            for fut in futs:
                fut.result()

    for d, traj, _, _ in render_jobs:
        lbw_str = (
            f"LBW: {traj.lbw.decision:13s} "
            f"[Edge:{traj.lbw.ultraedge} | Pitch:{traj.lbw.pitching} | Imp:{traj.lbw.impact} | Wkts:{traj.lbw.wickets}]"
            if traj.lbw else traj.verdict
        )
        print(
            f"  Delivery #{traj.delivery_id:02d} ({d.start_frame/cal.fps:5.2f}s): "
            f"{lbw_str} | {traj.speed_kmh:4.1f} km/h | err={traj.reproj_err_px:.1f}px"
        )

    (out_dir / "trajectories.json").write_text(json.dumps([asdict(t) for t in trajectories], indent=2))
    viewer_path = build_viewer(str(out_dir))
    print(f"Done! Outputs saved to {out_dir}/ (viewer: {viewer_path})")


if __name__ == "__main__":
    main()
