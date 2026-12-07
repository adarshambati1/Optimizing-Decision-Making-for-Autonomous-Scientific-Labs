"""Shared setup for the Results and Analysis figures: the 9 main-table agents, their families, names, colors.

Every figure script in figure_*/ imports this. Sources (read only, never written):
    results_fail05/leaderboard/campaigns.csv   the 5% failure-rate rerun on current code (Figures 1, 2, 4)
    figure_3/data/campaigns.csv                the free-experiment convergence run at 5% failures
                                               (a copy of results_fail05/paper_figures/figure_3/data/)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LEADERBOARD = REPO / "results_fail05" / "leaderboard" / "campaigns.csv"

DATASETS = ["p3ht", "perovskite", "crossed_barrel", "agnp"]
DS_LABEL = {"p3ht": "P3HT/CNT", "perovskite": "Perovskite", "crossed_barrel": "Crossed Barrel", "agnp": "AgNP"}

# family order used by every table and figure
FAMILIES = ["GP-EI with Stopping Rule", "Planners", "Learned"]
FAMILY_STYLE = {  # family -> (color, marker); the headline figure's palette
    "GP-EI with Stopping Rule": ("#f47230", "o"),   # GP-EI picks; only the stopping rule differs
    "Planners": ("#00b894", "^"),                   # lookahead search picks and stops
    "Learned": ("#f2a600", "D"),                    # GP-EI picks; a trained gate stops
}

# agent -> (family, table name, short plot label), in display order within each family.
# The paper's main agents. Cost-aware KG (kg_stop_1) is in the appendix; the never-stopping KG
# picker is dropped (the textbook pickers cover the picker comparison).
AGENTS = {
    "ei": ("GP-EI with Stopping Rule", "Never Stop", "Never Stop"),
    "voi_rule": ("GP-EI with Stopping Rule", "One-Step VOI Rule", "One-Step VOI"),
    "ucb_lcb_4": ("GP-EI with Stopping Rule", "UCB-LCB Regret Stopping", "UCB-LCB"),
    "pandora_stop": ("GP-EI with Stopping Rule", "Pandora's Box Stopping", "Pandora's Box"),
    "fs2": ("Planners", "Forward Search", "Forward Search"),
    "bb2": ("Planners", "Branch and Bound", "Branch and Bound"),
    "ss2": ("Planners", "Sparse Sampling", "Sparse Sampling"),
    "mcts": ("Planners", "MCTS", "MCTS"),
    "gate_hard_voi": ("Learned", "Learned Stopping Gate", "Learned Gate"),
}
FAMILY = {a: v[0] for a, v in AGENTS.items()}
NAME = {a: v[1] for a, v in AGENTS.items()}
SHORT = {a: v[2] for a, v in AGENTS.items()}
COLOR = {a: FAMILY_STYLE[f][0] for a, f in FAMILY.items()}

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def apply_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.dpi": 300,
    })
    return plt


def load_leaderboard():
    import pandas as pd
    df = pd.read_csv(LEADERBOARD)
    df = df[df.agent.isin(AGENTS)]
    missing = set(AGENTS) - set(df.agent)
    assert not missing, f"not in {LEADERBOARD}: {sorted(missing)}"
    counts = df.groupby(["agent", "dataset"]).size()
    assert (counts == counts.iloc[0]).all() and len(counts) == len(AGENTS) * len(DATASETS), "unbalanced runs"
    return df
