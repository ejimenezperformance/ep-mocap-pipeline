"""Stage 5 - metrics: full time-series signals and point-of-interest (POI) summaries.

Signals (per frame): pelvis and trunk rotation in the horizontal plane, hip-shoulder
separation, their angular velocities, throwing-hand speed.
POI (per trial): values at lead-foot contact (FC) and release (BR), peaks between them,
timing of peaks relative to release, and the pelvis-before-trunk sequence.
Marker-only definitions, chosen so they exist in both systems' marker sets.
"""
from __future__ import annotations

import numpy as np

from .events import speed


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = b - a
    return np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))


def signals(m: dict[str, np.ndarray], fs: float) -> dict[str, np.ndarray]:
    pelvis = _angle(m["LASI"], m["RASI"])
    trunk = _angle(m["LSHO"], m["RSHO"])
    sep = (pelvis - trunk + 180) % 360 - 180   # wrap to +-180 so unwrap offsets cancel
    return {"pelvis_rot_deg": pelvis, "trunk_rot_deg": trunk, "hip_shoulder_sep_deg": sep,
            "pelvis_av_dps": np.gradient(pelvis) * fs, "trunk_av_dps": np.gradient(trunk) * fs,
            "hand_speed_mps": speed(m["RHAND"], fs)}


def poi(sig: dict[str, np.ndarray], fs: float, fc: int | None, br: int) -> dict:
    out = {"fc_frame": fc, "br_frame": br, "poi_status": "ok"}
    if fc is None or fc >= br:
        out["poi_status"] = "no window start before release"
        return out
    seg = slice(fc, br + 1)
    pav, tav = np.abs(sig["pelvis_av_dps"]), np.abs(sig["trunk_av_dps"])
    if np.isnan(pav[seg]).all() or np.isnan(tav[seg]).all() or np.isnan(sig["hip_shoulder_sep_deg"][fc]):
        out["poi_status"] = "pelvis/trunk markers missing between FC and release"
        return out
    ip = fc + int(np.nanargmax(pav[seg]))
    it = fc + int(np.nanargmax(tav[seg]))
    out.update({
        "sep_at_window_start_deg": float(abs(sig["hip_shoulder_sep_deg"][fc])),
        "peak_sep_deg": float(np.nanmax(np.abs(sig["hip_shoulder_sep_deg"][seg]))),
        "peak_pelvis_av_dps": float(pav[ip]), "peak_trunk_av_dps": float(tav[it]),
        "pelvis_peak_ms_before_br": 1000 * (br - ip) / fs,
        "trunk_peak_ms_before_br": 1000 * (br - it) / fs,
        "pelvis_before_trunk": bool(ip < it),
        "peak_hand_speed_mps": float(np.nanmax(sig["hand_speed_mps"][: br + 1])),
        "window_to_br_ms": 1000 * (br - fc) / fs,
    })
    return out
