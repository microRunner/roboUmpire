"""UltraEdge (Snicko) audio analyzer for distinguishing wooden bat hits from pad/leg impacts."""

import subprocess
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


SPEED_OF_SOUND_MPS = 343.0


@dataclass
class UltraEdgeResult:
    bat_detected: bool
    contact_type: str        # "BAT HIT", "NO BAT (PAD)", "NO CONTACT"
    peak_amp: float          # Peak normalized amplitude [0..1] in impact window
    hp_rms: float            # High-frequency impulse RMS in impact window
    snr: float               # Signal-to-noise ratio vs quiet hallway baseline
    spike_offset_ms: float   # Time offset (ms) of peak relative to acoustic-aligned impact
    waveform: List[float] = field(default_factory=list)  # Downsampled envelope [-120ms..+120ms] for HUD


def load_mono_audio(video_path: str, sr: int = 48000) -> Optional[np.ndarray]:
    """Extract normalized float32 mono audio [-1..1] from video via ffmpeg."""
    try:
        raw = subprocess.check_output(
            [
                "ffmpeg", "-v", "error",
                "-i", video_path,
                "-ac", "1", "-ar", str(sr),
                "-f", "s16le", "-",
            ]
        )
        if not raw:
            return None
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None


def analyze_ultraedge(
    audio: Optional[np.ndarray],
    sr: int,
    impact_time_s: float,
    impact_z_m: float,
    bounce_time_s: Optional[float],
    impact_reason: str,
) -> UltraEdgeResult:
    """Detect wooden-bat acoustic spike at acoustic-aligned impact time (t_impact + Z / 343 m/s)."""
    if audio is None or len(audio) == 0:
        return UltraEdgeResult(False, "NO AUDIO", 0.0, 0.0, 0.0, 0.0, [])

    # Acoustic time-of-flight delay from impact to phone mic
    tof_s = max(0.0, impact_z_m) / SPEED_OF_SOUND_MPS
    t_center = impact_time_s + tof_s

    # Quiet baseline 0.45s..0.20s before bounce (or before impact)
    t_ref = bounce_time_s if bounce_time_s is not None else impact_time_s
    b0 = max(0, int((t_ref - 0.45) * sr))
    b1 = max(b0 + 100, int((t_ref - 0.20) * sr))
    base_seg = audio[b0:min(len(audio), b1)]
    base_rms = float(np.sqrt(np.mean(base_seg ** 2))) + 1e-5

    # Extract waveform envelope over [-120ms, +120ms] around t_center (60 bins of 4ms each)
    win_half_s = 0.120
    n_bins = 60
    w0 = int((t_center - win_half_s) * sr)
    w1 = int((t_center + win_half_s) * sr)
    seg_full = np.zeros(max(1, w1 - w0), dtype=np.float32)
    src0 = max(0, w0)
    src1 = min(len(audio), w1)
    if src1 > src0:
        seg_full[(src0 - w0):(src1 - w0)] = audio[src0:src1]

    # High-pass filter via first difference to isolate sharp wooden-bat crack over low thuds
    hp_full = np.diff(seg_full, prepend=seg_full[0])

    bin_size = max(1, len(seg_full) // n_bins)
    waveform = []
    for i in range(n_bins):
        chunk = seg_full[i * bin_size : (i + 1) * bin_size]
        waveform.append(float(np.max(np.abs(chunk))) if len(chunk) > 0 else 0.0)

    # Search tight impact window [-15ms, +45ms] around acoustic-aligned impact time
    # (accounts for +/-1 frame at 60fps = +/-16.7ms plus impact frame vs next deflection frame)
    s0 = int((t_center - 0.015) * sr)
    s1 = int((t_center + 0.045) * sr)
    imp_seg = audio[max(0, s0):min(len(audio), s1)]
    if len(imp_seg) < 10:
        return UltraEdgeResult(False, "NO CONTACT", 0.0, 0.0, 0.0, 0.0, waveform)

    # Scan 15ms sliding sub-windows to find sharpest impulse peak
    sub_len = int(0.015 * sr)
    best_peak = 0.0
    best_hp_rms = 0.0
    best_idx = 0
    step = max(1, sub_len // 4)
    for start in range(0, max(1, len(imp_seg) - sub_len + 1), step):
        sub = imp_seg[start : start + sub_len]
        pk = float(np.max(np.abs(sub)))
        hp = float(np.sqrt(np.mean(np.diff(sub) ** 2)))
        if hp > best_hp_rms:
            best_hp_rms = hp
            best_peak = pk
            best_idx = start + sub_len // 2

    spike_offset_ms = ((max(0, s0) + best_idx) / sr - t_center) * 1000.0
    snr = best_peak / base_rms

    # Classification:
    # - Sharp wooden bat strike in indoor hallway: peak >= 0.30 and high-freq RMS >= 0.020
    # - Floor bounce is ~0.18 peak / ~0.008 hp_rms; soft pad/leg is lower high-freq RMS
    # - No contact / dead-silent room noise (or occlusion without deflection)
    if (impact_reason != "deflection" and best_peak < 0.15) or (best_peak < 0.025 and best_hp_rms < 0.0015):
        return UltraEdgeResult(False, "NO CONTACT", best_peak, best_hp_rms, snr, spike_offset_ms, waveform)

    bat_hit = (best_peak >= 0.30 and best_hp_rms >= 0.020)
    contact_type = "BAT HIT" if bat_hit else "NO BAT (PAD)"
    return UltraEdgeResult(
        bat_detected=bat_hit,
        contact_type=contact_type,
        peak_amp=best_peak,
        hp_rms=best_hp_rms,
        snr=snr,
        spike_offset_ms=spike_offset_ms,
        waveform=waveform,
    )
