"""Stage 2 - data quality, per trial and per marker, before any processing.

Checks (thresholds in config/pipeline.yaml):
- required canonical markers present
- % missing frames and longest gap (ms) per marker, inside the analysis window
- spikes: frame-to-frame speed above a physiological limit (hand and ball get higher limits)
- rigid-body check on the pelvis markers, two different failure modes:
  * a sudden frame-to-frame jump in an inter-marker distance = label swap (FAIL)
  * a high but smooth CV = soft-tissue movement of skin markers (WARN). The first
    version used CV alone and flagged 87/102 Driveline throws; see README "Decisions".
- unlabeled trajectories left in the file are recorded (info only)
- the source's own status code, when it has one
Each trial gets PASS / WARN / FAIL with the reasons spelled out.
"""
from __future__ import annotations

import numpy as np

from .ingest import Trial
from .signal import longest_gap

OK_SOURCE_CODES = {None, "O", "WO"}
STATIC_CODES = {"D", "N"}


def window(trial: Trial) -> slice:
    if "start" in trial.events and "end" in trial.events:
        a = int(round(trial.events["start"] * trial.rate))
        b = int(round(trial.events["end"] * trial.rate)) + 1
        return slice(max(a, 0), min(b, trial.n_frames))
    return slice(0, trial.n_frames)


def spike_count(xyz: np.ndarray, fs: float, limit: float) -> int:
    v = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * fs
    return int(np.nansum(v > limit))


PELVIS_PAIRS = [("LASI", "RASI"), ("LPSI", "RPSI"), ("LASI", "LPSI"), ("RASI", "RPSI")]


def rigid_stats(trial: Trial, w: slice) -> tuple[float, float]:
    """(max CV %, max frame-to-frame jump % of mean) over the pelvis marker pairs."""
    m = trial.markers
    cvs, jumps = [], []
    for a, b in PELVIS_PAIRS:
        d = np.linalg.norm(m[a][w] - m[b][w], axis=1)
        ok = ~np.isnan(d)
        if ok.sum() > 10 and np.nanmean(d) > 0:
            mu = np.nanmean(d)
            cvs.append(100 * np.nanstd(d) / mu)
            jumps.append(100 * np.nanmax(np.abs(np.diff(d))) / mu)
    return (float(max(cvs)) if cvs else float("nan"), float(max(jumps)) if jumps else float("nan"))


def check(trial: Trial, cfg: dict) -> tuple[dict, list[dict]]:
    q = cfg["qa"]
    w = window(trial)
    fs = trial.rate
    marker_rows, fail, warn = [], [], []
    for name in cfg["canonical_required"] + (["BALL"] if "BALL" in trial.markers else []):
        xyz = trial.markers.get(name)
        present = xyz is not None and not np.isnan(xyz[:, 0]).all()
        seg = xyz[w] if present else None
        miss = float(100 * np.isnan(seg[:, 0]).mean()) if present else 100.0
        gap_ms = 1000 * longest_gap(seg[:, 0]) / fs if present else float("nan")
        limit = q["spike_speed_m_s"]["hand" if "HAND" in name else "ball" if name == "BALL" else "default"]
        spikes = spike_count(seg, fs, limit) if present else 0
        marker_rows.append({"trial_id": trial.trial_id, "marker": name, "present": present,
                            "missing_pct": round(miss, 2),
                            "longest_gap_ms": None if np.isnan(gap_ms) else round(gap_ms, 1),
                            "spikes": spikes})
        if name == "BALL":
            continue
        if not present:
            fail.append(f"{name} missing")
        elif miss > q["max_missing_pct_required"]:
            fail.append(f"{name} {miss:.0f}% missing")
        elif gap_ms > q["max_gap_ms"]:
            fail.append(f"{name} gap {gap_ms:.0f} ms")
        if spikes:
            warn.append(f"{name} {spikes} spike(s)")

    cv, jump = rigid_stats(trial, w)
    if jump > q["pelvis_jump_pct"]:
        fail.append(f"pelvis label swap (distance jump {jump:.0f}%)")
    elif cv > q["pelvis_rigid_cv_pct"]:
        warn.append(f"pelvis soft-tissue movement (CV {cv:.1f}%)")
    if trial.n_frames < q["min_frames"]:
        fail.append(f"only {trial.n_frames} frames")
    code = trial.meta.get("status_code")
    if code in STATIC_CODES:
        fail.append(f"static trial (source code {code})")
    elif code not in OK_SOURCE_CODES:
        warn.append(f"source status code {code}")
    status = "FAIL" if fail else ("WARN" if warn else "PASS")
    summary = {"trial_id": trial.trial_id, "qa_status": status, "qa_reasons": "; ".join(fail + warn),
               "pelvis_rigid_cv_pct": round(cv, 2), "pelvis_jump_pct": round(jump, 1), "window_frames": w.stop - w.start,
               "n_unlabeled": trial.meta.get("n_unlabeled", 0)}
    return summary, marker_rows
