"""Headline figure: net utility vs compute per decision for the 10 headline agents.

    python experiments/plots/headline.py      # after experiments/headline.py

Reads results/headline/table.csv; writes results/headline/figures/score_vs_compute.png.
Colors are the reference categorical palette (slots 1-4 by role, validated for color-vision
deficiency); each role also has its own marker shape and every point is labeled, so color
is never the only cue.
"""
from __future__ import annotations

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.analysis.style import GRID, INK, MUTED, apply_style  # noqa: E402
from autolab.paths import results  # noqa: E402

RESULTS = results("headline")
ROLES = {  # role -> (color, marker, legend label)
    "never stops": ("#257de0", "s", "Never stops (spends the budget)"),
    "stopping rule": ("#f47230", "o", "Stopping rule"),
    "planner": ("#00b894", "^", "Look-ahead planner"),
    "learned": ("#f2a600", "D", "Learned stopper"),
}
SHORT = {"ei": "GP-EI", "bb2": "Branch and bound d2", "voi_rule": "One-step VOI (ours)", "kg_stop_1": "Cost-aware KG",
         "pandora_stop": "Pandora (Xie et al.)", "ucb_lcb_4": "UCB-LCB (Makarova et al.)", "fs2": "Forward search d2", "ss2": "Sparse sampling d2",
         "mcts": "MCTS", "gate_hard_voi": "Learned gate"}
OFFSET = {"fs2": (-8, 16), "bb2": (8, 10), "voi_rule": (-8, 0), "ss2": (8, 0), "kg_stop_1": (7, -6),
          "mcts": (7, -6), "pandora_stop": (-8, 0), "ucb_lcb_4": (7, -13), "gate_hard_voi": (8, 0), "ei": (7, -4)}


def main():
    t = pd.read_csv(RESULTS / "table.csv", index_col="agent")
    t = t[t.role.isin(ROLES)]   # the main table only; appendix agents are not plotted
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    tie = t.loc["voi_rule", "net_utility"]
    ax.axhspan(tie - 2 * t.loc["voi_rule", "se"], tie + 2 * t.loc["voi_rule", "se"], color=GRID, alpha=0.6, lw=0,
               zorder=0)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    for a, r in t.iterrows():
        color, marker, _ = ROLES[r.role]
        ax.errorbar(r.sec_per_decision * 1000, r.net_utility, yerr=1.96 * r.se, fmt="none", ecolor=color,
                    elinewidth=1.2, capsize=0, zorder=2)
        ax.scatter(r.sec_per_decision * 1000, r.net_utility, s=46, marker=marker, color=color,
                   edgecolor="white", linewidth=1.5, zorder=3)
        dx, dy = OFFSET.get(a, (6, 0))
        ha = "right" if dx < 0 else "center" if dx == 0 else "left"
        ax.annotate(SHORT[a], (r.sec_per_decision * 1000, r.net_utility), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8, color=INK, ha=ha, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("Compute per decision (ms, log scale)")
    ax.set_ylabel("Net utility per campaign")
    ax.set_title("Stopping matters; deeper planning doesn't pay", color=INK, loc="left", fontsize=10, pad=18)
    ax.text(0.0, 1.015, "Mean over 4 datasets × 250 paired seeds; bars = 95% CI. Gray band: within 2 SE "
            "of the one-step rule.", transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom",
            ha="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([2, 5, 10, 20, 50, 100])
    handles = [plt.Line2D([], [], ls="none", marker=m, color=c, markeredgecolor="white", markersize=7, label=l)
               for c, m, l in ROLES.values()]
    ax.legend(handles=handles, loc="center right", frameon=False, fontsize=8)
    ax.set_xlim(left=ax.get_xlim()[0], right=ax.get_xlim()[1] * 2.5)
    (RESULTS / "figures").mkdir(exist_ok=True)
    out = RESULTS / "figures" / "score_vs_compute.png"
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
