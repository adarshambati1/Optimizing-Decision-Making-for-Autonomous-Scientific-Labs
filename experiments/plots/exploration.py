"""Figure for the exploration-strategy experiments: results/figures/benchmark.png

    python experiments/plots/exploration.py

Grouped by stopping rule (never stop / one-step rule / MCTS), one bar per
picker, so each picker's effect can be read within a group.
"""
import os


from autolab.paths import results
from autolab.analysis.grid import summarize

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autolab.analysis.style import DS_LABEL, present, GRID, INK, MUTED, apply_style  # noqa: E402
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

RESULTS = str(results("exploration"))
FIG = os.path.join(RESULTS, "figures")
os.makedirs(FIG, exist_ok=True)

STOPS = [("never", "Never stop\n(full budget)"), ("voi", "One-step rule\nstops"), ("mcts", "MCTS\nstops")]
PICKERS = ["ei", "greedy", "quantile", "ucb1", "thompson", "mcts"]
COLOR = {"ei": "#2a78d6", "greedy": "#9e9e9e", "quantile": "#1baf7a", "ucb1": "#eda100",
         "thompson": "#c2185b", "mcts": "#eb6834"}
LABEL = {"ei": "GP-EI", "greedy": "Greedy (highest mean)", "quantile": "Quantile (95%)",
         "ucb1": "UCB1 (Bayesian counts)", "thompson": "Thompson sampling", "mcts": "MCTS's own choice"}
apply_style()


def benchmark_figure():
    df = pd.read_csv(os.path.join(RESULTS, "benchmark.csv"))
    s = summarize(df).set_index(["dataset", "policy"])
    n = int(s["n"].max())
    rows = [("net_utility", "Net utility\n(payoff − costs)"),
            ("hit_target", "P(committed candidate\nmeets spec)"),
            ("n_measure", "Experiments run\n(of 50 allowed)")]
    DATASETS = present(df)
    fig, axes = plt.subplots(3, len(DATASETS), figsize=(14 * len(DATASETS) / 3, 8.5), sharex=True, squeeze=False)
    width = 0.13
    for j, ds in enumerate(DATASETS):
        for i, (col, ylab) in enumerate(rows):
            ax = axes[i, j]
            for g, (stop, _) in enumerate(STOPS):
                for b, pk in enumerate(PICKERS):
                    pol = f"{stop}_{pk}"
                    if (ds, pol) not in s.index:
                        continue
                    x = g + (b - 2.5) * width
                    err = s.loc[(ds, pol), "net_se"] if col == "net_utility" else None
                    ax.bar(x, s.loc[(ds, pol), col], width=width * 0.92, color=COLOR[pk],
                           yerr=err, error_kw=dict(ecolor=MUTED, lw=0.7))
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xticks(range(len(STOPS)))
            ax.set_xticklabels([lab for _, lab in STOPS])
            if i == 0:
                ax.set_title(DS_LABEL[ds], fontsize=11)
            if j == 0:
                ax.set_ylabel(ylab)
    fig.legend([Patch(color=COLOR[p]) for p in PICKERS], [LABEL[p] for p in PICKERS],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"Which experiment to run: exploration strategies (ADM 15.4) under three stopping rules "
                 f"({n} paired seeds; ±1 SE)", fontsize=10)
    fig.savefig(os.path.join(FIG, "benchmark.png"))
    plt.close(fig)


if __name__ == "__main__":
    benchmark_figure()
    print("wrote", FIG)
