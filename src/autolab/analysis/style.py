"""One plot style for every figure in the project.

    from autolab.analysis.style import DS_LABEL, GRID, INK, MUTED, apply_style
    apply_style()

Figures keep their own color/label tables for agents that only they show; the
core agents use AGENT_COLOR so they look the same in every figure.
"""
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DS_LABEL = {"p3ht": "P3HT/CNT", "perovskite": "Perovskite", "crossed_barrel": "Crossed barrel"}
DATASETS = ["p3ht", "perovskite", "crossed_barrel"]
AGENT_COLOR = {"ei": "#2a78d6", "mcts": "#eb6834", "voi_rule": "#1baf7a", "gate": "#6250d6"}

RC = {
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
}


def apply_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)
