"""External checks that do not depend on this pipeline's own choices.

1. Published values: Marsh et al. (2018, PeerJ 6:e6003) report, for these same Driveline
   pitchers at initial testing, max pelvis angular velocity 733 +- 104 deg/s and max torso
   angular velocity 966 +- 96 deg/s (values as tabulated in the author's replication repo
   ep-pitcher-biomech-replication, results/published_comparison.csv). This pipeline's
   marker-only definitions are compared per pitcher (mean of that pitcher's throws).
2. Filter sensitivity: Driveline's residual-analysis cutoff reached the top of the search
   range, so peak angular velocities are recomputed at 13.4, 20 Hz and the chosen cutoff.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import events as ev
from . import metrics as mt
from .ingest import load_config
from .pipeline import OUT, PROC, ingest_and_qa, process_trial

PUBLISHED = {"peak_pelvis_av_dps": (733, 104), "peak_trunk_av_dps": (966, 96)}


def published_check(trials: pd.DataFrame) -> pd.DataFrame:
    d = trials[(trials.source == "driveline") & (trials.phase == "initial") & (trials.poi_status == "ok")]
    per = d.groupby("subject")[list(PUBLISHED)].mean()
    rows = []
    for k, (mu, sd) in PUBLISHED.items():
        rows.append({"metric": k, "published_mean": mu, "published_sd": sd, "ours_mean": round(per[k].mean(), 1),
                     "ours_sd": round(per[k].std(), 1), "n_pitchers": int(per[k].notna().sum()),
                     "diff_in_published_sd": round((per[k].mean() - mu) / sd, 2)})
    return pd.DataFrame(rows)


def cutoff_sensitivity(cfg: dict, cut_choice: dict) -> pd.DataFrame:
    tr, qa_t, _ = ingest_and_qa(cfg)
    ok = set(qa_t.loc[qa_t.qa_status != "FAIL", "trial_id"])
    dl = [t for t in tr if t.source == "driveline" and t.trial_id in ok]
    rows = []
    for label, fc in [("13.4 Hz", 13.4), ("20 Hz", 20.0), ("chosen", None)]:
        cuts = dict(cut_choice) if fc is None else {("driveline", "hand"): fc, ("driveline", "body"): fc}
        vals = []
        for t in dl:
            row, m = process_trial(t, cuts, cfg)
            if row["fc_frame_markers"] is None:
                continue
            p = mt.poi(mt.signals(m, t.rate), t.rate, int(row["fc_frame_markers"]), int(row["peak_hand_frame"]))
            if p.get("poi_status") == "ok":
                vals.append(p)
        v = pd.DataFrame(vals)
        rows.append({"filter": label, "n": len(v), "peak_pelvis_av_dps": round(v.peak_pelvis_av_dps.median(), 0),
                     "peak_trunk_av_dps": round(v.peak_trunk_av_dps.median(), 0),
                     "peak_hand_speed_mps": round(v.peak_hand_speed_mps.median(), 1),
                     "peak_sep_deg": round(v.peak_sep_deg.median(), 1)})
    return pd.DataFrame(rows)


def run() -> dict:
    cfg = load_config()
    trials = pd.read_parquet(PROC / "trials.parquet")
    pub = published_check(trials)
    cut = pd.read_csv(OUT / "cutoffs.csv")
    choice = {(r.source, r.group): r.cutoff_hz for r in cut.itertuples()}
    sens = cutoff_sensitivity(cfg, choice)
    pub.to_csv(OUT / "validation_published.csv", index=False)
    sens.to_csv(OUT / "cutoff_sensitivity.csv", index=False)
    return {"published": pub.to_dict("records"), "cutoff_sensitivity": sens.to_dict("records")}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
