"""Figure 1: net utility of each agent on each of the four datasets.

    python paper_figures/figure_1/make_table.py

Reads results_fail05/leaderboard/campaigns.csv (250 seeds per dataset). Writes figure_1/table.csv.
Rows are sorted by Overall, best first.
Overall is the per-seed mean over the four datasets (datasets weighted equally, as in the
leaderboard); its SE is taken over seeds. Hit Rate is the share of all campaigns that ended
committed to a top-5% material.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATASETS, DS_LABEL, FAMILY, NAME, load_leaderboard  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent / "table.csv"


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def main():
    df = load_leaderboard()
    rows = []
    for a, g in df.groupby("agent"):
        r = {"agent": a}
        for ds in DATASETS:
            x = g[g.dataset == ds].net_utility
            r[DS_LABEL[ds]], r[f"{DS_LABEL[ds]} SE"] = x.mean(), se(x)
        per_seed = g.groupby("seed").net_utility.mean()
        r["Overall"], r["Overall SE"] = per_seed.mean(), se(per_seed)
        r["Hit Rate (%)"] = 100 * g.hit_target.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    t["Agent"] = t.agent.map(NAME)
    t["Family"] = t.agent.map(FAMILY)
    t = t.sort_values("Overall", ascending=False)

    cols = ["Agent", "Family"]
    for ds in DATASETS:
        cols += [DS_LABEL[ds], f"{DS_LABEL[ds]} SE"]
    cols += ["Overall", "Overall SE", "Hit Rate (%)"]
    t = t[cols].round(3)
    t["Hit Rate (%)"] = t["Hit Rate (%)"].round(1)
    t.to_csv(OUT, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
