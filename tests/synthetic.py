"""Synthetic throws with known answers, written as real C3D files.

The 'thrower' moves along +X, lifts the lead (left) foot and lands it at FC_FRAME,
and the right hand reaches peak speed at PEAK_FRAME. Options reproduce what the two
real systems differ in: units (m vs mm), vertical axis (Y-up vs Z-up), label prefix,
left-handedness, gaps, spikes and a pelvis label swap.
"""
from __future__ import annotations

import ezc3d
import numpy as np

FS = 240.0
N = 360
FC_FRAME = 200
PEAK_FRAME = 260

BODY = {  # standing position (x forward, y left, z up), meters
    "LASI": (0.10, 0.12, 0.95), "RASI": (0.10, -0.12, 0.95), "LPSI": (-0.08, 0.05, 1.00),
    "RPSI": (-0.08, -0.05, 1.00), "C7": (-0.05, 0.0, 1.45), "STRN": (0.08, 0.0, 1.30),
    "LSHO": (0.0, 0.18, 1.42), "RSHO": (0.0, -0.18, 1.42), "LHEE": (-0.05, 0.12, 0.05),
    "RHEE": (-0.05, -0.12, 0.05), "LTOE": (0.15, 0.12, 0.03), "RTOE": (0.15, -0.12, 0.03),
}


def throw(lefty=False):
    t = np.arange(N)
    out = {}
    drift = np.clip((t - 100) / (PEAK_FRAME - 100), 0, 1) * 0.9          # pelvis travels 0.9 m
    for name, (x, y, z) in BODY.items():
        p = np.tile([x, y, z], (N, 1)).astype(float)
        if name[1:] in ("HEE", "TOE") and name[0] == "L":                # lead foot: lift then land
            lift = np.where((t > 120) & (t < FC_FRAME), np.sin(np.pi * (t - 120) / (FC_FRAME - 120)) * 0.45, 0)
            p[:, 2] += lift
            p[:, 0] += np.clip((t - 120) / (FC_FRAME - 120), 0, 1) * 1.2
        elif name[1:] not in ("HEE", "TOE"):
            p[:, 0] += drift
        out[name] = p
    hand_speed = 25 * np.exp(-0.5 * ((t - PEAK_FRAME) / 10) ** 2)         # m/s, peaks at PEAK_FRAME
    x = np.cumsum(hand_speed) / FS
    out["RFIN"] = np.column_stack([x, np.full(N, -0.25), np.full(N, 1.6)])
    out["LFIN"] = np.column_stack([drift, np.full(N, 0.30), np.full(N, 1.1)])
    if lefty:  # mirror: everything swaps side, y flips
        m = {}
        for k, v in out.items():
            v = v.copy()
            v[:, 1] *= -1
            m[("R" + k[1:]) if k[0] == "L" else ("L" + k[1:]) if k[0] == "R" else k] = v
        out = m
    return out


def write_c3d(path, markers, units="m", y_up=False, prefix="", rate=FS):
    names = list(markers)
    arr = np.ones((4, len(names), N))
    for i, n in enumerate(names):
        v = markers[n].copy()
        if y_up:
            v = v[:, [0, 2, 1]] * np.array([1, 1, -1])   # z->y up (still right-handed)
        arr[:3, i, :] = (v * (1000 if units == "mm" else 1)).T
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [rate]
    c["parameters"]["POINT"]["LABELS"]["value"] = tuple(prefix + n for n in names)
    c["data"]["points"] = arr
    c.add_parameter("POINT", "UNITS", units)
    c.write(str(path))
    return path


def synth_config(tmp_glob):
    return {
        "sources": {"synth": {"system": "synthetic", "license": "n/a", "glob": tmp_glob, "label_prefix": "Skeleton2_",
                              "markers": {"LASI": "LASI", "RASI": "RASI", "LPSI": "LPSI", "RPSI": "RPSI", "C7": "C7",
                                          "STRN": "STRN", "LSHO": "LSHO", "RSHO": "RSHO", "LHAND": "LFIN",
                                          "RHAND": "RFIN", "LHEEL": "LHEE", "RHEEL": "RHEE", "LTOE": "LTOE",
                                          "RTOE": "RTOE"}}},
        "canonical_required": ["LASI", "RASI", "LPSI", "RPSI", "C7", "LSHO", "RSHO", "LHAND", "RHAND",
                               "LHEEL", "RHEEL", "LTOE", "RTOE"],
        "qa": {"max_missing_pct_required": 10, "max_gap_ms": 50,
               "spike_speed_m_s": {"default": 15, "hand": 45, "ball": 60}, "pelvis_rigid_cv_pct": 5, "pelvis_jump_pct": 15,
               "min_frames": 100},
    }
