"""Figure 2: overall net utility vs compute time per decision, one point per agent.

    python paper_figures/figure_2/make_figure.py

Reads results/leaderboard/campaigns.csv. Writes figure_2/{data.csv, score_vs_compute_time.png}.
Net utility: per-seed mean over the four datasets, bars = 95% CI over 250 seeds. Compute time:
mean wall-clock seconds per decision over all campaigns, measured during the leaderboard run on
one machine (a relative scale, not an absolute cost).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (FAMILIES, FAMILY, FAMILY_STYLE, INK, MUTED, SHORT, apply_style,  # noqa: E402
                    load_leaderboard)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
# label offsets in points (dx, dy); tuned so no two labels collide
OFFSET = {"fs2": (-7, 12), "bb2": (7, 4), "voi_rule": (-7, 0), "ss2": (-4, -48), "kg_stop_1": (7, -4),
          "mcts": (7, -6), "pandora_stop": (7, 0), "ucb_lcb_4": (7, -6), "gate_hard_voi": (-7, 0),
          "ei": (7, 0), "kg": (7, 0)}
LEADER = {"ss2"}   # labels placed away from a crowded point get a thin leader line


def main():
    df = load_leaderboard()
    rows = []
    for a, g in df.groupby("agent"):
        per_seed = g.groupby("seed").net_utility.mean()
        rows.append({"Agent": SHORT[a], "agent": a, "Family": FAMILY[a],
                     "Net Utility": per_seed.mean(), "Net Utility SE": per_seed.std(ddof=1) / np.sqrt(len(per_seed)),
                     "Compute Time per Decision (ms)": 1000 * g.sec_per_decision.mean()})
    t = pd.DataFrame(rows).sort_values("Net Utility", ascending=False)
    t.drop(columns="agent").round(4).to_csv(HERE / "data.csv", index=False)

    plt = apply_style()
    import matplotlib.ticker as mt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    for _, r in t.iterrows():
        color, marker = FAMILY_STYLE[r.Family]
        x, y = r["Compute Time per Decision (ms)"], r["Net Utility"]
        ax.errorbar(x, y, yerr=1.96 * r["Net Utility SE"], fmt="none", ecolor=color, elinewidth=1.2, zorder=2)
        ax.scatter(x, y, s=46, marker=marker, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy = OFFSET.get(r.agent, (7, 0))
        lead = dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4) if r.agent in LEADER else None
        ax.annotate(r.Agent, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK,
                    ha="right" if dx < 0 else "left", va="center", arrowprops=lead)
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100])
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlim(1.4, 150)
    ax.set_xlabel("Compute time per decision (ms, log scale)")
    ax.set_ylabel("Net utility per research trajectory")
    handles = [plt.Line2D([], [], ls="none", marker=FAMILY_STYLE[f][1], color=FAMILY_STYLE[f][0],
                          markeredgecolor="white", markersize=7, label=f) for f in FAMILIES]
    ax.legend(handles=handles, loc="center right", frameon=False, fontsize=8, title="Family",
              title_fontsize=8)
    fig.savefig(HERE / "score_vs_compute_time.png")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
