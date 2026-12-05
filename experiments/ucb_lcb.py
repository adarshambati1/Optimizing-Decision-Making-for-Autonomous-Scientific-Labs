"""Regret-bound (UCB-LCB) stopping vs the one-step VOI rule.

    python experiments/ucb_lcb.py               # 250 paired seeds, default settings, all 4 datasets
    python experiments/ucb_lcb.py --seeds 5     # quick smoke run

ucb_lcb_<c>: GP-EI picks; stop when max UCB - max tested LCB <= c * reading-noise sd
(Makarova et al. 2022; c = 1 is their default). The task gives no c, so several are run and
the best is reported IN HINDSIGHT (an optimistic view of the rule).
Reference agents, same seeds: ei (never stops), voi_rule, pandora_stop. All pick with GP-EI,
so only the stopping rule differs.

Writes results/ucb_lcb/{campaigns.csv, summary.txt}.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.agents.registry import make_policy  # noqa: E402
from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

RESULTS = results("ucb_lcb")
CS = (1.0, 2.0, 4.0, 6.0, 8.0)
AGENTS = ["ei", "voi_rule", "pandora_stop"] + [f"ucb_lcb_{c:g}" for c in CS]


def build(name):
    if name.startswith("ucb_lcb_"):
        return make_policy("ucb_lcb", c=float(name.split("_")[-1]))
    return make_policy(name)


_POOLS: dict = {}


def job(args):
    agent, ds, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    r = run_episode(_POOLS[ds], TaskConfig(), build(agent), seed)
    return dict(agent=agent, dataset=ds, seed=seed, net_utility=r["net_utility"], n_measure=r["n_measure"],
                hit_target=r["hit_target"], committed=r["committed"], wall_time=r["wall_time"])


def paired(df, a, b):
    """Mean of a - b over datasets and seeds, with z from per-seed means (pairs on dataset and seed)."""
    piv = df.pivot_table(index=["dataset", "seed"], columns="agent", values="net_utility")
    d = (piv[a] - piv[b]).groupby(level="seed").mean()
    return d.mean(), d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))


def summarize(df: pd.DataFrame) -> str:
    dss = [d for d in DATASETS if d in set(df.dataset)]
    m = df.groupby(["agent", "dataset"]).net_utility.mean().unstack()[dss]
    m["mean"] = m.mean(axis=1)
    m["experiments"] = df.groupby("agent").n_measure.mean()
    m["sec/campaign"] = df.groupby("agent").wall_time.mean()
    m = m.sort_values("mean", ascending=False)
    out = [f"Default settings, {df.seed.nunique()} paired seeds per dataset. Mean net utility.\n",
           m.to_string(float_format=lambda v: f"{v:.3f}"), ""]
    ucbs = [a for a in m.index if a.startswith("ucb_lcb_")]
    best = max(ucbs, key=lambda a: m.loc[a, "mean"]) if ucbs else None
    out.append("Paired differences (a - b, z):")
    pairs = [("voi_rule", best, f"one-step VOI vs UCB-LCB at the best c ({best}, chosen in hindsight)"),
             ("voi_rule", "ucb_lcb_1", "one-step VOI vs UCB-LCB at the paper's default c = 1"),
             ("pandora_stop", best, "Pandora vs UCB-LCB at the best c"),
             (best, "ei", "UCB-LCB at the best c vs never stopping")]
    for a, b, what in pairs:
        if a in m.index and b in m.index:
            d, z = paired(df, a, b)
            out.append(f"  {a} - {b}: {d:+.3f} (z {z:+.1f})   {what}")
    if best:
        out.append("\nPer-dataset best c (it does not transfer if these differ): "
                   + ", ".join(f"{ds} {max(ucbs, key=lambda a: m.loc[a, ds])}" for ds in dss))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    a = ap.parse_args()
    js = [(ag, ds, s) for ag in a.agents for ds in a.datasets for s in range(a.seeds)]
    with mp.Pool(os.cpu_count()) as pool:
        rows = list(pool.imap_unordered(job, js, chunksize=4))
    df = pd.DataFrame(rows).sort_values(["agent", "dataset", "seed"])
    df.to_csv(RESULTS / "campaigns.csv", index=False)
    text = summarize(df)
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
