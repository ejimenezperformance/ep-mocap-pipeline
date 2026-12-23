"""Stage 1 - ingest: raw C3D from any configured system -> one standard trial object.

Standardization (system-agnostic from here on):
- canonical marker names (config marker map), missing markers kept as all-NaN
- units converted to meters (C3D POINT:UNITS)
- vertical axis detected (head/pelvis above feet) and rotated to Z-up
- invalid samples (residual < 0, zeros, NaN) set to NaN
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import ezc3d
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
UNIT_SCALE = {"m": 1.0, "mm": 1e-3, "cm": 1e-2}


def load_config(path: Path | None = None) -> dict:
    return yaml.safe_load(open(path or ROOT / "config" / "pipeline.yaml", encoding="utf-8"))


@dataclass
class Trial:
    trial_id: str
    source: str
    subject: str
    rate: float
    markers: dict[str, np.ndarray]          # canonical name -> (n_frames, 3) meters, Z-up
    meta: dict = field(default_factory=dict)
    events: dict[str, float] = field(default_factory=dict)   # name -> seconds
    analog: dict[str, np.ndarray] = field(default_factory=dict)
    analog_rate: float | None = None

    @property
    def n_frames(self) -> int:
        return next(iter(self.markers.values())).shape[0]

    @property
    def time(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.rate


def _vertical_axis(pts: np.ndarray, idx: dict[str, int]) -> int:
    """Axis along which pelvis/head sit highest above heel markers."""
    up = [k for k in ("C7", "LASI", "RASI") if k in idx]
    down = [k for k in ("LHEEL", "RHEEL", "LTOE", "RTOE") if k in idx]
    if not up or not down:
        return 2
    hi = np.nanmean(pts[:, [idx[k] for k in up], :], axis=(1, 2))
    lo = np.nanmean(pts[:, [idx[k] for k in down], :], axis=(1, 2))
    return int(np.nanargmax(np.abs(hi - lo)))


def read_c3d(path: Path, source: str, cfg: dict) -> Trial:
    scfg = cfg["sources"][source]
    c = ezc3d.c3d(str(path))
    p = c["parameters"]
    labels = [l.strip() for l in p["POINT"]["LABELS"]["value"]]
    prefix = scfg.get("label_prefix", "")
    clean = [l[len(prefix):] if prefix and l.startswith(prefix) else l for l in labels]
    units = p["POINT"]["UNITS"]["value"][0].strip().lower()
    scale = UNIT_SCALE.get(units)
    if scale is None:
        raise ValueError(f"unknown POINT:UNITS '{units}' in {path.name}")
    rate = float(p["POINT"]["RATE"]["value"][0])

    pts = c["data"]["points"][:3].astype(float) * scale            # (3, n_markers, n_frames)
    res = c["data"]["meta_points"]["residuals"][0]
    bad = (res < 0) | np.all(pts == 0, axis=0) | np.isnan(pts).any(axis=0)
    pts[:, bad] = np.nan

    canon_idx = {}
    for canon, raw in scfg["markers"].items():
        if raw in clean:
            canon_idx[canon] = clean.index(raw)
    ax = _vertical_axis(pts, canon_idx)
    order = [i for i in range(3) if i != ax] + [ax]                 # move vertical to Z
    pts = pts[order]
    if np.nanmean(pts[2, [canon_idx[k] for k in ("C7",) if k in canon_idx], :]) < 0:
        pts[2] *= -1
        pts[1] *= -1                                                # keep right-handed frame

    n = pts.shape[2]
    markers = {k: (pts[:, canon_idx[k], :].T.copy() if k in canon_idx else np.full((n, 3), np.nan))
               for k in scfg["markers"]}
    meta = {"system": scfg["system"], "license": scfg["license"], "file": path.name,
            "units_raw": units, "rate": rate, "n_labels": len(labels),
            "n_unlabeled": sum(1 for l in labels if l.lower().startswith("unlabeled") or l.startswith("*")),
            "vertical_axis_raw": "xyz"[ax],
            "manufacturer": " ".join(p.get("MANUFACTURER", {}).get("SOFTWARE", {}).get("value", []))}
    meta.update(parse_name(path, source))

    events = {}
    ev = p.get("EVENT", {})
    if ev and "event_order" in scfg:
        times = np.array(ev["TIMES"]["value"])[1]
        for name, t in zip(scfg["event_order"], sorted(times)):
            events[name] = float(t)
        meta["event_labels_raw"] = "|".join(ev["LABELS"]["value"])

    analog, arate = {}, None
    if "ANALOG" in p and c["data"]["analogs"].size:
        arate = float(p["ANALOG"]["RATE"]["value"][0])
        alabels = [l.strip() for l in p["ANALOG"]["LABELS"]["value"]]
        for k in ("Fz1", "Fz2"):
            if k in alabels:
                analog[k] = c["data"]["analogs"][0, alabels.index(k), :].astype(float)

    tid = f"{source}:{meta['subject']}:{meta['trial_key']}"
    return Trial(tid, source, meta["subject"], rate, markers, meta, events, analog, arate)


DL_NAME = re.compile(r"Athlete (\d+)\s+([\d.]+)?\s*(?:motion|model)(?: throw (\d+))?", re.I)
OZ_NAME = re.compile(r"S(\d+)_(N?DP)_(\d+)_([A-Z]+)")


def parse_name(path: Path, source: str) -> dict:
    if source == "driveline":
        m = DL_NAME.search(path.stem)
        phase = path.parent.name
        athlete, mph, throw = m.group(1), m.group(2), m.group(3)
        return {"subject": f"A{int(athlete):02d}", "phase": phase,
                "trial_key": f"{phase}-{path.stem.replace(' ', '_')}",
                "ball_speed_mph": float(mph) if mph else None, "throw_side_label": None,
                "status_code": None}
    m = OZ_NAME.search(path.stem)
    subj, side, num, code = m.groups()
    return {"subject": f"S{subj}", "phase": path.parent.name, "trial_key": f"{path.parent.name}-{side}-{num}",
            "ball_speed_mph": None, "throw_side_label": side, "status_code": code}
