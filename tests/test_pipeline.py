"""Known-answer tests in both directions. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ep_mocap import events as ev  # noqa: E402
from ep_mocap import qa  # noqa: E402
from ep_mocap import signal as sg  # noqa: E402
from ep_mocap.ingest import read_c3d  # noqa: E402
from ep_mocap.pipeline import calibrate_release  # noqa: E402
from synthetic import FC_FRAME, FS, PEAK_FRAME, synth_config, throw, write_c3d  # noqa: E402


def _read(tmp_path, markers, **kw):
    f = write_c3d(tmp_path / "Athlete 1 80.0 motion throw 1.c3d", markers, prefix="Skeleton2_", **kw)
    return read_c3d(f, "synth", synth_config(str(tmp_path / "*.c3d")))


# --- ingest -------------------------------------------------------------------------
@pytest.mark.parametrize("units,y_up", [("m", False), ("mm", False), ("mm", True), ("m", True)])
def test_units_and_vertical_axis_are_standardized(tmp_path, units, y_up, monkeypatch):
    import ep_mocap.ingest as ing
    monkeypatch.setattr(ing, "parse_name", lambda p, s: {"subject": "A01", "trial_key": "k"})
    t = _read(tmp_path, throw(), units=units, y_up=y_up)
    assert abs(np.nanmean(t.markers["C7"][:, 2]) - 1.45) < 0.01      # meters, Z-up
    assert t.meta["vertical_axis_raw"] == ("y" if y_up else "z")


# --- signal -------------------------------------------------------------------------
def test_gap_fill_short_only():
    x = np.sin(np.linspace(0, 6, 400))
    y = x.copy()
    y[50:55] = np.nan          # 5 frames: fillable
    y[200:240] = np.nan        # 40 frames: too long
    f = sg.fill_gaps(y, max_frames=10)
    assert np.allclose(f[50:55], x[50:55], atol=1e-3)
    assert np.isnan(f[200:240]).all()


def test_lowpass_keeps_signal_removes_noise():
    t = np.arange(0, 3, 1 / FS)
    clean = np.sin(2 * np.pi * 3 * t)
    noisy = clean + 0.2 * np.sin(2 * np.pi * 60 * t)
    out = sg.lowpass(noisy, 12, FS)
    assert np.abs(out - clean)[50:-50].max() < 0.03


def test_residual_cutoff_is_sensible():
    rng = np.random.default_rng(0)
    t = np.arange(0, 3, 1 / FS)
    x = np.sin(2 * np.pi * 2 * t) + 0.5 * np.sin(2 * np.pi * 5 * t) + rng.normal(0, 0.01, len(t))
    fc = sg.residual_cutoff(x, FS, 4, 30)
    assert 5 <= fc <= 20


# --- QA (both directions) -------------------------------------------------------------
def test_qa_clean_trial_passes(tmp_path, monkeypatch):
    import ep_mocap.ingest as ing
    monkeypatch.setattr(ing, "parse_name", lambda p, s: {"subject": "A01", "trial_key": "k"})
    t = _read(tmp_path, throw())
    s, _ = qa.check(t, synth_config(""))
    assert s["qa_status"] == "PASS", s["qa_reasons"]


def test_qa_catches_label_swap_gap_and_spike(tmp_path, monkeypatch):
    import ep_mocap.ingest as ing
    monkeypatch.setattr(ing, "parse_name", lambda p, s: {"subject": "A01", "trial_key": "k"})
    m = throw()
    a, b = m["LASI"].copy(), m["LPSI"].copy()
    m["LASI"][150:], m["LPSI"][150:] = b[150:], a[150:]     # label swap mid-trial
    t = _read(tmp_path, m)
    s, _ = qa.check(t, synth_config(""))
    assert s["qa_status"] == "FAIL" and "rigid" in s["qa_reasons"]

    m = throw()
    m["C7"][100:130] = np.nan                                 # 30 frames = 125 ms gap
    m["LSHO"][80] += 0.5                                      # spike
    t = _read(tmp_path, m)
    s, rows = qa.check(t, synth_config(""))
    assert s["qa_status"] == "FAIL" and "C7 gap" in s["qa_reasons"]
    assert {r["marker"]: r["spikes"] for r in rows}["LSHO"] >= 1


# --- events -------------------------------------------------------------------------
@pytest.mark.parametrize("lefty", [False, True])
def test_events_recover_known_frames(tmp_path, lefty, monkeypatch):
    import ep_mocap.ingest as ing
    monkeypatch.setattr(ing, "parse_name", lambda p, s: {"subject": "A01", "trial_key": "k"})
    t = _read(tmp_path, throw(lefty=lefty))
    side = ev.throwing_side(t.markers, FS)
    assert side == ("L" if lefty else "R")
    m = ev.align(t.markers, side, FS)
    pk = ev.peak_hand_frame(m, "R", FS)
    assert abs(pk - PEAK_FRAME) <= 1
    fc = ev.foot_contact_frame(m, FS, pk)
    assert fc is not None and abs(fc - FC_FRAME) <= 3
    assert np.nanmean(np.diff(np.nanmean(np.stack([m[k] for k in ("LASI", "RASI")]), 0)[:, 0])) > 0  # +X


def test_plate_onset():
    class T:  # minimal stand-in
        analog_rate = 1000.0
        analog = {"Fz1": np.r_[np.zeros(800), np.full(1200, -600.0)], "Fz2": np.full(2000, -500.0)}
    assert abs(ev.plate_contact_time(T, 0.1, 1.9) - 0.800) < 0.002


def test_release_offset_learned_out_of_sample():
    rng = np.random.default_rng(1)
    rows, meta = [], []
    for subj in ("S1", "S2"):
        for i in range(60):
            tp = rng.uniform(1, 2)
            rows.append({"trial_id": f"{subj}-{i}", "t_peak_hand_s": tp,
                         "t_release_vicon_s": tp + 0.012 + rng.normal(0, 0.002), "t_release_ball_s": None})
            meta.append({"trial_id": f"{subj}-{i}", "subject": subj, "source": "ozkaya", "qa_status": "PASS",
                         "status_code": "O"})
    off, res = calibrate_release(pd.DataFrame(rows), pd.DataFrame(meta))
    assert abs(off - 12) < 1.5 and res["S2_abs_error_ms_median"] < 3
