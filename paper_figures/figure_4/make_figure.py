"""Figure 4: mean experiments until each agent terminates (commits or abandons), per dataset.

    python paper_figures/figure_4/make_figure.py

Reads results_fail10/leaderboard/campaigns.csv (250 seeds per dataset). Writes
figure_4/{data.csv, experiments_to_termination.png}. One bar per agent, colored by family;
error bars are 95% CIs over the 250 campaigns. A campaign terminates when the agent commits to
a material or abandons; agents that never stop terminate at the 50-experiment budget.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (AGENTS, COLOR, DATASETS, DS_LABEL, FAMILIES, FAMILY, FAMILY_STYLE, INK,  # noqa: E402
                    SHORT, apply_style, load_leaderboard)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    df = load_leaderboard()
    order = list(AGENTS)   # grouped by family, in the family order every figure uses
    rows = []
    for a in order:
        g = df[df.agent == a]
        r = {"Agent": SHORT[a], "Family": FAMILY[a]}
        for ds in DATASETS:
            x = g[g.dataset == ds].n_measure
            r[f"{DS_LABEL[ds]} Mean Experiments"] = x.mean()
            r[f"{DS_LABEL[ds]} SE"] = x.std(ddof=1) / np.sqrt(len(x))
        per_seed = g.groupby("seed").n_measure.mean()
        r["Overall Mean Experiments"] = per_seed.mean()
        r["Overall SE"] = per_seed.std(ddof=1) / np.sqrt(len(per_seed))
        rows.append(r)
    t = pd.DataFrame(rows)
    t.round(3).to_csv(HERE / "data.csv", index=False)

    # small gaps between families so the grouping reads at a glance
    xs, x = [], 0.0
    for i, a in enumerate(order):
        if i and FAMILY[a] != FAMILY[order[i - 1]]:
            x += 0.6
        xs.append(x)
        x += 1.0

    plt = apply_style()
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_STYLE[f][0], label=f) for f in FAMILIES]
    for vertical in (False, True):
        if vertical:   # panels stacked top to bottom; agent names only under the bottom panel
            fig, axes = plt.subplots(len(DATASETS), 1, figsize=(5.6, 11), sharex=True, sharey=True)
        else:
            fig, axes = plt.subplots(1, len(DATASETS), figsize=(13, 3.9), sharey=True)
        for ax, ds in zip(axes, DATASETS):
            m, se = t[f"{DS_LABEL[ds]} Mean Experiments"], t[f"{DS_LABEL[ds]} SE"]
            ax.bar(xs, m, width=0.8, color=[COLOR[a] for a in order], zorder=2)
            ax.errorbar(xs, m, yerr=1.96 * se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
            ax.set_title(DS_LABEL[ds], color=INK)
            ax.set_xticks(xs)
            ax.set_xticklabels([SHORT[a] for a in order], rotation=55, ha="right", rotation_mode="anchor",
                               fontsize=7.5)
            ax.grid(axis="x", visible=False)
            ax.set_ylim(0, 52)
        if vertical:
            fig.supylabel("Mean experiments until commit or abandon", fontsize=9, color=INK)
            fig.tight_layout()
            fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0),
                       title="Family", title_fontsize=8)
            fig.savefig(HERE / "experiments_to_termination_vertical.png")
        else:
            axes[0].set_ylabel("Mean experiments until\ncommit or abandon")
            fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1),
                       title="Family", title_fontsize=8)
            fig.tight_layout()
            fig.savefig(HERE / "experiments_to_termination.png")
        plt.close(fig)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
