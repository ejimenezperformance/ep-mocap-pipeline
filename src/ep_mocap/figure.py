"""README figure: QA outcome per capture system, and event-detection error against
independent references. Status is written on the bars, never encoded by color alone."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pipeline import OUT, PROC
from .ingest import ROOT

NAVY, GOLD, OFF, GRAY, INK, LIGHT = "#0B1B33", "#B8862A", "#F5F3EC", "#8A8F98", "#1E2530", "#C9CED8"


def main():
    t = pd.read_parquet(PROC / "trials.parquet")
    res = json.loads((OUT / "results.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), dpi=170, gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor(OFF)

    ax = axes[0]
    systems = [("driveline", "Driveline\nOptiTrack · 240 Hz"), ("ozkaya", "Ozkaya\nVicon · 200 Hz")]
    colors = {"PASS": NAVY, "WARN": GOLD, "FAIL": GRAY}
    for i, (src, lab) in enumerate(systems):
        c = t[t.source == src].qa_status.value_counts()
        n = c.sum()
        left = 0
        for st in ("PASS", "WARN", "FAIL"):
            v = 100 * c.get(st, 0) / n
            ax.barh(i, v, left=left, color=colors[st], height=0.5, edgecolor=OFF, linewidth=2)
            left += v
        ax.text(0, i + 0.42, "   ".join(f"{st} {c.get(st, 0)} ({100 * c.get(st, 0) / n:.0f}%)"
                                       for st in ("PASS", "WARN", "FAIL")) + f"   n={n}",
                va="center", fontsize=8.8, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([s[1] for s in systems])
    ax.set_xlim(0, 100)
    ax.set_ylim(1.75, -0.45)
    ax.set_xlabel("% of trials", color=INK)
    ax.set_title("Data quality per capture system", loc="left", fontsize=11, color=INK)

    ax = axes[1]
    o = t[(t.source == "ozkaya") & (t.qa_status != "FAIL")]
    rel = res["release_validation"]
    s2 = o[(o.subject == "S2") & o.t_release_vicon_s.notna() & ~o.status_code.isin(["B", "S"])]
    e_rel = (1000 * (s2.t_release_vicon_s - s2.t_peak_hand_s) - rel["offset_ms_learned_on_S1"]).abs()
    b = o[~o.status_code.isin(["B", "S"])].dropna(subset=["t_release_ball_s", "t_release_vicon_s"])
    e_ball = (1000 * (b.t_release_ball_s - b.t_release_vicon_s)).abs()
    fo = res["foot_off_validation_vs_force_plates"]
    f = o[~o.status_code.isin(["F", "P", "L"]) & (o.subject == "S2")].dropna(subset=["t_fo_markers_s", "t_fo_plate_s"])
    e_fo = (1000 * (f.t_fo_markers_s - f.t_fo_plate_s) - fo["offset_ms_learned_on_S1"]).abs()
    rows = [("Release from hand speed\nvs Vicon event (S2, out of sample)", e_rel),
            ("Release from ball marker\nvs Vicon event", e_ball),
            ("Rear-foot off from markers\nvs force plate (S2, out of sample)", e_fo)]
    for i, (lab, e) in enumerate(rows):
        e = e.dropna().values
        q1, med, q3, p90 = np.percentile(e, [25, 50, 75, 90])
        ax.plot([0, p90], [i, i], color=LIGHT, lw=2, solid_capstyle="round")
        ax.plot([q1, q3], [i, i], color=NAVY, lw=7, solid_capstyle="round")
        ax.scatter([med], [i], color=GOLD, s=60, zorder=3, edgecolor=NAVY)
        ax.text(p90 + 2, i, f"median {med:.0f} ms · n={len(e)}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("Absolute error (ms). Bar: middle 50%. Line: to 90th pct.", color=INK)
    ax.set_title("Event detection vs independent references", loc="left", fontsize=11, color=INK)

    for ax in axes:
        ax.set_facecolor(OFF)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK)
    fig.suptitle("Two motion-capture systems, one pipeline: 1,002 throws ingested, checked and validated",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.01, "Driveline 2018 (CC BY 4.0) and Ozkaya et al. 2018 (CC0), raw C3D from figshare.  ·  Emerson Performance",
             fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "pipeline_summary.png", facecolor=OFF)


if __name__ == "__main__":
    main()
