"""Stage 4 - events from markers alone (works for any system), plus independent
references where a source has them (Vicon release event, force plates).

- throwing hand: the hand with the higher peak speed
- frame alignment: +X = direction the pelvis travels toward release; left-handed throws
  are mirrored (Y flipped) so every trial reads as a right-handed throw
- release: time of peak throwing-hand speed + an offset learned on one subject and
  applied out of sample (see pipeline.calibrate_release)
- lead-foot contact: after the lead foot's highest point, the first frame where its
  lowest marker returns to within `foot_contact_height_m` of its landing height and its
  vertical speed is low
- rear-foot off: first frame after movement start where the rear foot rises
  `foot_off_rise_m` above its standing height while moving up
- force-plate foot-off (Ozkaya only): the plate that is loaded at movement start and
  unloads before release; validates the marker-based foot-off with an independent sensor.
  (In Ozkaya's task the lead foot never leaves the ground, so lead-foot contact does not
  exist there; the rear foot lifts and is the event both sensors see.)
"""
from __future__ import annotations

import numpy as np

from .ingest import Trial


def speed(xyz: np.ndarray, fs: float) -> np.ndarray:
    return np.linalg.norm(np.gradient(xyz, axis=0), axis=1) * fs


def throwing_side(m: dict[str, np.ndarray], fs: float) -> str:
    l = np.nanmax(speed(m["LHAND"], fs)) if not np.isnan(m["LHAND"]).all() else 0
    r = np.nanmax(speed(m["RHAND"], fs)) if not np.isnan(m["RHAND"]).all() else 0
    return "R" if r >= l else "L"


def peak_hand_frame(m: dict[str, np.ndarray], side: str, fs: float) -> int:
    return int(np.nanargmax(speed(m[f"{side}HAND"], fs)))


def align(m: dict[str, np.ndarray], side: str, fs: float) -> dict[str, np.ndarray]:
    """Rotate about Z so the pelvis moves along +X up to peak hand speed; mirror lefties."""
    pel = np.nanmean(np.stack([m[k] for k in ("LASI", "RASI", "LPSI", "RPSI")]), axis=0)
    k = peak_hand_frame(m, side, fs)
    valid = np.flatnonzero(~np.isnan(pel[: k + 1, 0]))
    if len(valid) < 2:
        return m
    d = pel[valid[-1], :2] - pel[valid[0], :2]
    th = -np.arctan2(d[1], d[0])
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    out = {n: v @ R.T for n, v in m.items()}
    if side == "L":
        mir = {}
        for n, v in out.items():
            v = v.copy()
            v[:, 1] *= -1
            swap = ("R" + n[1:]) if n.startswith("L") else ("L" + n[1:]) if n.startswith("R") else n
            mir[swap if swap in out else n] = v
        out = mir
    return out


def foot_contact_frame(m: dict[str, np.ndarray], fs: float, before: int,
                       height_tol: float = 0.06, speed_tol: float = 0.5) -> int | None:
    """Lead foot = L after mirroring (right-handed convention)."""
    foot = np.nanmin(np.stack([m["LHEEL"][:, 2], m["LTOE"][:, 2]]), axis=0)
    if np.isnan(foot[:before]).all():
        return None
    vz = np.gradient(foot) * fs
    top = int(np.nanargmax(foot[:before]))
    land = np.nanmin(foot[top:before + 1]) if before > top else np.nan
    for i in range(top, before + 1):
        if foot[i] <= land + height_tol and abs(vz[i]) <= speed_tol:
            return i
    return None


def plate_contact_time(trial: Trial, t_lo: float, t_hi: float, threshold_n: float = 20.0) -> float | None:
    """Onset (s) of vertical force on the plate that is unloaded at movement start and
    loaded before release - i.e., the plate the lead foot lands on."""
    if not trial.analog or trial.analog_rate is None:
        return None
    fs = trial.analog_rate
    a, b = int(t_lo * fs), int(t_hi * fs)
    best = None
    for fz in trial.analog.values():
        f = np.abs(fz - np.median(fz[: max(int(0.05 * fs), 10)]))
        if a >= len(f) or f[a] > threshold_n:
            continue
        on = np.flatnonzero(f[a:b] > threshold_n)
        if len(on):
            t = (a + on[0]) / fs
            best = t if best is None else min(best, t)
    return best


def foot_off_frame(m: dict[str, np.ndarray], fs: float, start: int, before: int, rise: float = 0.02) -> int | None:
    """Rear foot = R after mirroring (right-handed convention)."""
    foot = np.nanmin(np.stack([m["RHEEL"][:, 2], m["RTOE"][:, 2]]), axis=0)
    if np.isnan(foot[start:before]).all():
        return None
    stand = np.nanmedian(foot[max(start - int(0.1 * fs), 0):start + 1])
    vz = np.gradient(foot) * fs
    for i in range(start, before):
        if foot[i] > stand + rise and vz[i] > 0:
            return i
    return None


def plate_unload_time(trial: Trial, t_lo: float, t_hi: float, threshold_n: float = 20.0) -> float | None:
    """Time (s) the plate loaded at movement start drops below threshold before release."""
    if not trial.analog or trial.analog_rate is None:
        return None
    fs = trial.analog_rate
    a, b = int(t_lo * fs), int(t_hi * fs)
    best = None
    for fz in trial.analog.values():
        f = np.abs(fz)
        if a >= len(f) or f[a] < 5 * threshold_n:
            continue
        off = np.flatnonzero(f[a:b] < threshold_n)
        if len(off):
            t = (a + off[0]) / fs
            best = t if best is None else min(best, t)
    return best
