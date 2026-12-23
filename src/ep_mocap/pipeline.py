"""End-to-end pipeline: ingest -> QA -> cutoff selection -> signal processing ->
events -> metrics -> validation -> storage. Each stage is a function so the Airflow
DAG (dags/mocap_pipeline.py) and the CLI run the same code.

Usage:  python -m ep_mocap.pipeline            (all stages)
"""
from __future__ import annotations

import glob
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import events as ev
from . import metrics as mt
from . import qa
from . import signal as sg
from .ingest import ROOT, Trial, load_config, read_c3d

PROC = ROOT / "data" / "processed"
OUT = ROOT / "output"
HAND = {"LHAND", "RHAND", "BALL"}


def discover(cfg: dict) -> list[tuple[str, str]]:
    files = []
    for src, s in cfg["sources"].items():
        files += [(src, f) for f in sorted(glob.glob(str(ROOT / s["glob"])))]
    return files


def _ingest_qa(args):
    src, f = args
    cfg = load_config()
    try:
        t = read_c3d(Path(f), src, cfg)
    except Exception as exc:  # noqa: BLE001 - a broken file is a QA result, not a crash
        return None, {"trial_id": f"{src}:?:{Path(f).name}", "qa_status": "FAIL",
                      "qa_reasons": f"unreadable: {exc}"}, []
    summary, rows = qa.check(t, cfg)
    return t, summary, rows


def ingest_and_qa(cfg: dict, workers: int = 2):
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_ingest_qa, discover(cfg), chunksize=8))
    trials = [r[0] for r in res if r[0] is not None]
    qa_trials = pd.DataFrame([r[1] for r in res])
    qa_markers = pd.DataFrame([row for r in res for row in r[2]])
    return trials, qa_trials, qa_markers


def choose_cutoffs(trials: list[Trial], qa_trials: pd.DataFrame, cfg: dict, n_sample: int = 40) -> pd.DataFrame:
    """Winter residual analysis on a sample of usable trials, per source and marker group."""
    lo, hi = cfg["signal"]["cutoff_search_hz"]
    ok = set(qa_trials.loc[qa_trials.qa_status != "FAIL", "trial_id"])
    rows = []
    rng = np.random.default_rng(7)
    for src in sorted({t.source for t in trials}):
        pool = [t for t in trials if t.source == src and t.trial_id in ok]
        for t in rng.permutation(len(pool))[:n_sample]:
            tr = pool[t]
            for name, xyz in tr.markers.items():
                if np.isnan(xyz[:, 0]).all():
                    continue
                for k in range(3):
                    fc = sg.residual_cutoff(sg.fill_gaps(xyz[:, k], int(0.05 * tr.rate)), tr.rate, lo, hi)
                    rows.append({"source": src, "group": "hand" if name in HAND else "body", "fc": fc})
    d = pd.DataFrame(rows).dropna()
    return d.groupby(["source", "group"])["fc"].median().round(1).rename("cutoff_hz").reset_index()


def process_trial(t: Trial, cutoffs: dict, cfg: dict) -> tuple[dict, dict[str, np.ndarray]]:
    gapf = int(cfg["signal"]["gap_fill_max_ms"] / 1000 * t.rate)
    order = cfg["signal"]["butter_order"]
    m = {n: sg.process_marker(x, t.rate, cutoffs[(t.source, "hand" if n in HAND else "body")], gapf, order)
         for n, x in t.markers.items()}
    side = ev.throwing_side(m, t.rate)
    m = ev.align(m, side, t.rate)
    pk = ev.peak_hand_frame(m, "R", t.rate)
    fc = ev.foot_contact_frame(m, t.rate, pk, cfg["events"]["foot_contact_height_m"],
                               cfg["events"]["foot_contact_speed_m_s"])
    start = int(round(t.events["start"] * t.rate)) if "start" in t.events else 0
    fo = ev.foot_off_frame(m, t.rate, start, pk, cfg["events"]["foot_off_rise_m"])
    row = {"trial_id": t.trial_id, "throw_side": side, "peak_hand_frame": pk,
           "fo_frame_markers": fo, "t_fo_markers_s": None if fo is None else fo / t.rate,
           "start_frame": start if "start" in t.events else None,
           "t_peak_hand_s": pk / t.rate, "fc_frame_markers": fc,
           "t_fc_markers_s": None if fc is None else fc / t.rate,
           "t_release_vicon_s": t.events.get("release"), "t_start_s": t.events.get("start")}
    if t.events.get("start") is not None and t.events.get("release") is not None:
        row["t_fo_plate_s"] = ev.plate_unload_time(t, t.events["start"], t.events["release"])
    if "BALL" in m and not np.isnan(m["BALL"][:, 0]).all():
        # The ball marker is lost within a few frames of release, so release = onset of
        # ball-hand separation (> 1 cm above the pre-release baseline), searched from
        # 150 ms before peak hand speed; if it never shows, the last frame the ball is seen.
        d = np.linalg.norm(m["BALL"] - m["RHAND"], axis=1)
        lo = max(pk - int(0.15 * t.rate), 1)
        base = np.nanmedian(d[max(lo - int(0.1 * t.rate), 0):lo])
        idx = np.arange(len(d))
        on = np.flatnonzero((d > base + 0.01) & (idx >= lo) & (idx <= pk + int(0.1 * t.rate)))
        seen = np.flatnonzero(~np.isnan(d) & (idx >= lo) & (idx <= pk + int(0.1 * t.rate)))
        row["t_release_ball_s"] = (on[0] if len(on) else seen[-1]) / t.rate if (len(on) or len(seen)) else None
    return row, m


def calibrate_release(ev_df: pd.DataFrame, meta: pd.DataFrame) -> tuple[float, dict]:
    """Learn the peak-hand -> release offset on Ozkaya S1; evaluate on S2 (out of sample)."""
    d = ev_df.merge(meta[["trial_id", "subject", "source", "qa_status", "status_code"]], on="trial_id")
    d = d[(d.source == "ozkaya") & d.t_release_vicon_s.notna() & (d.qa_status != "FAIL")
          & ~d.status_code.isin(["B", "S"])]
    d["off_ms"] = 1000 * (d.t_release_vicon_s - d.t_peak_hand_s)
    train, test = d[d.subject == "S1"], d[d.subject == "S2"]
    off = float(train.off_ms.median())
    err = test.off_ms - off
    res = {"offset_ms_learned_on_S1": round(off, 1), "n_train": int(len(train)), "n_test_S2": int(len(test)),
           "S2_abs_error_ms_median": round(float(err.abs().median()), 1),
           "S2_abs_error_ms_p90": round(float(err.abs().quantile(0.9)), 1),
           "S2_bias_ms": round(float(err.mean()), 1),
           "S2_within_10ms_pct": round(float(100 * (err.abs() <= 10).mean()), 1)}
    b = d.dropna(subset=["t_release_ball_s"])
    be = 1000 * (b.t_release_ball_s - b.t_release_vicon_s)
    res.update({"ball_vs_vicon_n": int(len(b)), "ball_vs_vicon_abs_error_ms_median": round(float(be.abs().median()), 1)})
    return off, res


def validate_foot_off(ev_df: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """Marker-based rear-foot off vs force-plate unloading (independent sensor)."""
    d = ev_df.merge(meta[["trial_id", "source", "qa_status", "status_code"]], on="trial_id")
    d = d[(d.source == "ozkaya") & (d.qa_status != "FAIL") & ~d.status_code.isin(["F", "P", "L"])]
    d = d.dropna(subset=["t_fo_markers_s", "t_fo_plate_s"])
    d = d.merge(meta[["trial_id", "subject"]], on="trial_id")
    d["err"] = 1000 * (d.t_fo_markers_s - d.t_fo_plate_s)
    off = float(d.loc[d.subject == "S1", "err"].median())          # learned on S1
    e = d.loc[d.subject == "S2", "err"] - off                       # tested on S2
    return {"n_all": int(len(d)), "raw_bias_ms_all": round(float(d.err.mean()), 1),
            "raw_abs_error_ms_median_all": round(float(d.err.abs().median()), 1),
            "offset_ms_learned_on_S1": round(off, 1), "n_test_S2": int(len(e)),
            "S2_abs_error_ms_median": round(float(e.abs().median()), 1),
            "S2_abs_error_ms_p90": round(float(e.abs().quantile(0.9)), 1),
            "S2_within_25ms_pct": round(float(100 * (e.abs() <= 25).mean()), 1)}


def run(write: bool = True) -> dict:
    cfg = load_config()
    PROC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    trials, qa_trials, qa_markers = ingest_and_qa(cfg)
    meta = pd.DataFrame([{"trial_id": t.trial_id, "source": t.source, "subject": t.subject,
                          "rate_hz": t.rate, "n_frames": t.n_frames, **{k: v for k, v in t.meta.items()
                          if k not in ("subject",)}} for t in trials])
    meta = meta.merge(qa_trials, on="trial_id", how="right")
    cut = choose_cutoffs(trials, qa_trials, cfg)
    cutoffs = {(r.source, r.group): r.cutoff_hz for r in cut.itertuples()}

    usable = [t for t in trials if meta.set_index("trial_id").loc[t.trial_id, "qa_status"] != "FAIL"]
    ev_rows, processed = [], {}
    for t in usable:
        row, m = process_trial(t, cutoffs, cfg)
        ev_rows.append(row)
        processed[t.trial_id] = (t, m)
    ev_df = pd.DataFrame(ev_rows)
    off_ms, rel_val = calibrate_release(ev_df, meta)
    fo_val = validate_foot_off(ev_df, meta)
    src_of = meta.set_index("trial_id")["source"]
    offsets = {"ozkaya": off_ms, **cfg["events"]["release_offset_by_source"]}

    poi_rows, ts = [], []
    for r in ev_df.itertuples():
        t, m = processed[r.trial_id]
        br = int(round(r.peak_hand_frame + offsets[t.source] / 1000 * t.rate))
        br = min(max(br, 0), t.n_frames - 1)
        # window start: lead-foot contact where the lead foot strides (Driveline);
        # movement start where it stays planted (Ozkaya)
        if t.source == "ozkaya" and not pd.isna(r.start_frame):
            w0, w0_name = int(r.start_frame), "movement_start"
        else:
            w0 = None if pd.isna(r.fc_frame_markers) else int(r.fc_frame_markers)
            w0_name = "lead_foot_contact"
        sig = mt.signals(m, t.rate)
        poi_rows.append({"trial_id": r.trial_id, "window_start_event": w0_name, **mt.poi(sig, t.rate, w0, br)})
        frame = pd.DataFrame({"trial_id": t.trial_id, "source": t.source, "subject": t.subject,
                              "frame": np.arange(t.n_frames), "t_s": t.time.round(5)})
        for n, x in m.items():
            for k, ax in enumerate("xyz"):
                frame[f"{n}_{ax}"] = x[:, k].astype("float32")
        for n, x in sig.items():
            frame[n] = x.astype("float32")
        ts.append(frame)

    poi = pd.DataFrame(poi_rows)
    trials_tbl = meta.merge(ev_df, on="trial_id", how="left").merge(poi, on="trial_id", how="left")
    results = {"n_files": int(len(qa_trials)), "qa_status": qa_trials.qa_status.value_counts().to_dict(),
               "cutoffs_hz": {f"{a}/{b}": c for (a, b), c in cutoffs.items()},
               "release_validation": rel_val, "foot_off_validation_vs_force_plates": fo_val,
               "release_offset_ms_by_source": offsets}
    if write:
        trials_tbl.to_parquet(PROC / "trials.parquet", index=False)
        qa_markers.to_parquet(PROC / "qa_markers.parquet", index=False)
        pd.concat(ts, ignore_index=True).to_parquet(PROC / "timeseries", partition_cols=["source", "subject"],
                                                    index=False, existing_data_behavior="delete_matching")
        cut.to_csv(OUT / "cutoffs.csv", index=False)
        (OUT / "results.json").write_text(json.dumps(results, indent=2, default=str))
        trials_tbl.drop(columns=[c for c in trials_tbl.columns if c.startswith("event_labels")], errors="ignore") \
            .to_csv(OUT / "trials.csv", index=False)
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
