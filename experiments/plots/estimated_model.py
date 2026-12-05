"""Estimated-model figure: does the ranking survive when the agent must estimate the world?

    python experiments/plots/estimated_model.py      # after experiments/estimated_model.py

Reads results/estimated_model/campaigns.csv; writes
results/estimated_model/figures/arms.png. One panel per world condition; for each agent,
three points: assumes the defaults (fixed), estimates the rates online (estimated), told the
truth (known). Score = net utility averaged over the 4 datasets, +-1 standard error over the
paired seeds. bc_mcts is sunsetted and left out (its rows stay in the CSV).
Colors are reference-palette slots 1-3 (validated for color-vision deficiency); each arm
also has its own marker shape, so color is never the only cue.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.analysis.style import INK, MUTED, apply_style  # noqa: E402
from autolab.paths import results  # noqa: E402

RESULTS = results("estimated_model")
AGENTS = ["ei", "pandora_stop", "gate", "mcts", "voi_rule", "fs2"]
SHORT = {"ei": "GP-EI", "pandora_stop": "Pandora", "gate": "Learned gate", "mcts": "MCTS",
         "voi_rule": "One-step VOI", "fs2": "Fwd search d2"}
ARMS = {  # arm -> (color, marker, legend label)
    "fixed": ("#257de0", "s", "Assumes the defaults"),
    "estimated": ("#f47230", "o", "Estimates the rates online"),
    "known": ("#00b894", "^", "Told the true rates"),
}
CONDS = {"default": "Default world", "fail_0": "No failures", "fail_0.3": "Failure rate 0.3",
         "outlier_0": "No outliers", "outlier_0.2": "Outlier rate 0.2", "noise_x0.5": "Noise × 0.5",
         "noise_x2": "Noise × 2", "noise_x4": "Noise × 4"}


def main():
    df = pd.read_csv(RESULTS / "campaigns.csv")
    df = df[df.agent.isin(AGENTS)]
    # in the default world "known" is the same run as "fixed" (the defaults are the truth); not stored twice
    df = pd.concat([df, df[(df.condition == "default") & (df.arm == "fixed")].assign(arm="known")])
    per_seed = df.groupby(["condition", "arm", "agent", "seed"]).net_utility.mean()   # mean over datasets
    g = per_seed.groupby(["condition", "arm", "agent"])
    mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.size())
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    x = np.arange(len(AGENTS))
    for ax, (c, title) in zip(axes.flat, CONDS.items()):
        for i, (arm, (col, mk, _)) in enumerate(ARMS.items()):
            xs = x + (i - 1) * 0.22
            m = [mean[(c, arm, a)] for a in AGENTS]
            e = [se[(c, arm, a)] for a in AGENTS]
            ax.errorbar(xs, m, yerr=e, fmt=mk, color=col, ms=6, lw=1, capsize=0,
                        mec="white", mew=0.6, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xticks(x, [SHORT[a] for a in AGENTS], fontsize=7.5, rotation=35, ha="right",
                      rotation_mode="anchor")
    for ax in axes[:, 0]:
        ax.set_ylabel("Net utility (mean of 4 datasets)")
    handles = [plt.Line2D([], [], color=c, marker=mk, ls="", ms=7, label=lab) for c, mk, lab in ARMS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    n = int(g.size().max())
    fig.suptitle(f"Knowing the world's rates vs estimating them ({n} paired seeds, ±1 SE). "
                 "The stoppers beat GP-EI in every arm; estimating costs little.", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    out = RESULTS / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "arms.png")
    plt.close(fig)
    print("wrote", out / "arms.png")


if __name__ == "__main__":
    main()
