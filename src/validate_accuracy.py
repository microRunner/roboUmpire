"""Ground-truth holdout test: truncate clean deliveries early and measure prediction error."""

import json
import math
from pathlib import Path

from calibrate import CalibrationResult
from config import DEFAULT_CONFIG
from physics import fit_3d_trajectory
from tracker import BallDetection, DeliveryTrack


def run_holdout_validation(cal_path: str = "output/calibration.json", tracks_path: str = "output/tracks.json") -> None:
    cal = CalibrationResult(**json.loads(Path(cal_path).read_text()))
    raw_tracks = json.loads(Path(tracks_path).read_text())

    print("=== Holdout Prediction Validation (masking last N frames before end) ===")
    for rt in raw_tracks:
        dets = [BallDetection(**d) for d in rt["detections"]]
        imp_idx = rt["impact_idx"] if rt["impact_idx"] is not None else len(dets) - 1
        clean = dets[: imp_idx + 1]
        if len(clean) < 12:
            continue

        # Hold out the last 4 clean frames and evaluate how accurately the model predicts them!
        holdout = 4
        truncated = DeliveryTrack(
            delivery_id=rt["delivery_id"],
            start_frame=rt["start_frame"],
            end_frame=clean[-holdout - 1].frame_idx,
            detections=clean[:-holdout],
            bounce_idx=rt["bounce_idx"] if (rt["bounce_idx"] is not None and rt["bounce_idx"] < len(clean) - holdout) else None,
            impact_idx=len(clean) - holdout - 1,
            impact_reason="holdout_test",
        )
        traj = fit_3d_trajectory(truncated, cal, DEFAULT_CONFIG)
        if traj is None or not traj.curve:
            continue

        # Compare predicted curve against the held-out real detections
        errs = []
        for gt in clean[-holdout:]:
            # Find closest point in time on traj.curve
            closest = min(traj.curve, key=lambda p: abs(p.t - gt.time_s))
            errs.append(math.hypot(closest.u - gt.u, closest.v - gt.v))

        mean_e = sum(errs) / len(errs)
        max_e = max(errs)
        print(
            f"  Delivery #{rt['delivery_id']:02d}: held out {holdout} frames "
            f"(+{holdout/cal.fps*1000:.0f}ms) -> mean err = {mean_e:.1f} px, max err = {max_e:.1f} px "
            f"| verdict={traj.verdict} ({traj.confidence})"
        )


if __name__ == "__main__":
    run_holdout_validation()
