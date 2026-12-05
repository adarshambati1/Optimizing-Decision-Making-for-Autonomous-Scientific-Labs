"""Summaries and paired comparisons of benchmark results.

summarize and paired_difference come from the baselines study (originally src/autolab/analysis/grid.py);
pareto is from the trade analysis (originally experiments/trade.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["dataset", "policy"])
    return g.agg(net_utility=("net_utility", "mean"),
                 net_se=("net_utility", lambda x: x.std(ddof=1) / len(x) ** 0.5),
                 frac_oracle=("frac_oracle", "mean"),
                 hit_target=("hit_target", "mean"),
                 abandon=("committed", lambda x: 1 - x.mean()),
                 regret=("regret", "mean"),
                 spend=("spend", "mean"),
                 n_measure=("n_measure", "mean"),
                 sec=("wall_time", "mean"),
                 n=("seed", "count")).reset_index()


def paired_difference(df: pd.DataFrame, a: str = "mcts", b: str = "ei") -> pd.DataFrame:
    """Per-dataset mean of (a - b) net utility on identical seeds, with SE."""
    rows = []
    for ds, g in df.groupby("dataset"):
        piv = g.pivot_table(index="seed", columns="policy", values="net_utility")
        d = piv[a] - piv[b]
        se = d.std(ddof=1) / len(d) ** 0.5
        rows.append(dict(dataset=ds, diff=d.mean(), se=se, z=d.mean() / se, n=len(d)))
    return pd.DataFrame(rows)


def pareto(points: pd.DataFrame) -> pd.Series:
    """True for points no other point beats on both metrics (fewer experiments, higher hit rate)."""
    x, y = points.n_measure.to_numpy(), points.hit_target.to_numpy()
    keep = []
    for i in range(len(x)):
        dominated = np.any((x <= x[i]) & (y >= y[i]) & ((x < x[i]) | (y > y[i])))
        keep.append(not dominated)
    return pd.Series(keep, index=points.index)
