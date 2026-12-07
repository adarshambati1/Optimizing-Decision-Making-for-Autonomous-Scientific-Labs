"""Figure 3: how fast each agent's best guess becomes a top-5% material when experiments are free.

    python paper_figures/figure_3/make_figure.py      # after run_convergence.py

Reads figure_3/data/campaigns.csv (no-cost task, cap 50, 250 seeds per dataset). Writes
figure_3/{curves.csv, convergence.png, convergence_vertical.png, convergence_grid.png}
(the same four panels side by side, stacked, and 2x2). For each agent, dataset and t = 1..50: the percent of
campaigns whose best guess (the material it would commit to now) is a top-5% material and stays
one for the rest of the campaign, after t experiments ("identified" in experiments/convergence.py).
A campaign that stops before getting there never counts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import AGENTS, COLOR, DATASETS, DS_LABEL, FAMILIES, FAMILY, INK, SHORT, apply_style  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
CAP = 50
DASHES = ["-", "--", ":", "-."]   # line style tells agents within a family apart
LAYOUTS = {   # name -> (rows, columns, figure size in inches, output file); same four panels each
    "horizontal": (1, 4, (13, 3.6), "convergence.png"),
    "vertical": (4, 1, (5.6, 11), "convergence_vertical.png"),
    "grid": (2, 2, (8.4, 7), "convergence_grid.png"),
}


def main():
    df = pd.read_csv(HERE / "data" / "campaigns.csv")
    assert set(AGENTS) <= set(df.agent), sorted(set(AGENTS) - set(df.agent))
    df = df[df.agent.isin(AGENTS)]   # the data also has the appendix agents
    rows = [dict(Agent=SHORT[a], Family=FAMILY[a], Dataset=DS_LABEL[ds], Experiments=t,
                 **{"Best Guess Top 5% (%)": 100 * (g.identified <= t).mean()})
            for (a, ds), g in df.groupby(["agent", "dataset"]) for t in range(1, CAP + 1)]
    cv = pd.DataFrame(rows)
    cv.round(2).to_csv(HERE / "curves.csv", index=False)

    style = {}
    for f in FAMILIES:
        for i, a in enumerate(a for a in AGENTS if FAMILY[a] == f):
            style[a] = DASHES[i]

    plt = apply_style()
    ylabel = "Research trajectories whose best guess is a top-5% material (%)"
    for layout, (nrows, ncols, size, out) in LAYOUTS.items():
        fig, axes = plt.subplots(nrows, ncols, figsize=size, sharex=True, sharey=True)
        axes = axes.ravel()
        for i, (ax, ds) in enumerate(zip(axes, DATASETS)):
            for a in AGENTS:
                g = cv[(cv.Agent == SHORT[a]) & (cv.Dataset == DS_LABEL[ds])]
                ax.plot(g.Experiments, g["Best Guess Top 5% (%)"], color=COLOR[a], ls=style[a], lw=1.5,
                        label=SHORT[a])
            ax.set_title(DS_LABEL[ds], color=INK)
            ax.set_xlim(0, CAP)
            ax.set_ylim(0, 100)
            if i >= len(DATASETS) - ncols:   # x label on the bottom row only
                ax.set_xlabel("Experiments run")
        h, lab = axes[0].get_legend_handles_labels()
        if layout == "horizontal":
            axes[0].set_ylabel(ylabel.replace(" whose best ", " whose best\n"))
            fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.13))
            fig.tight_layout()
        else:
            fig.supylabel(ylabel, fontsize=9, color=INK)
            fig.tight_layout()
            fig.legend(h, lab, loc="upper center", ncol=3 if layout == "vertical" else 4, frameon=False,
                       bbox_to_anchor=(0.5, 0.0))
        fig.savefig(HERE / out)
        plt.close(fig)
    print(cv[cv.Experiments.isin([10, 20, 30, 50])].pivot_table(
        index="Agent", columns=["Dataset", "Experiments"], values="Best Guess Top 5% (%)").round(0).to_string())


if __name__ == "__main__":
    main()
