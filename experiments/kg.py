"""Knowledge-gradient baselines: is our one-step VOI rule just KG, and does the task's reward matter?

    python experiments/kg.py                 # 250 paired seeds, default settings, all 4 datasets
    python experiments/kg.py --seeds 5       # quick smoke run

Agents (autolab.agents.kg):
    kg            KG picks, spends the whole budget           vs ei:        KG vs EI as a picker
    kg_voi        KG picks, one-step VOI stops                vs voi_rule:  same stopping, picker differs
    kg_stop_<lam> KG picks and stops when lam * KG <= cost    vs voi_rule:  same one-step idea, but KG's
                  (standard cost-aware KG). lam = payoff per   "best mean" reward instead of the task's
                  objective sd; the task gives no lam, so      commit/abandon reward
                  several are run and the best is reported
                  IN HINDSIGHT (an optimistic view of kg_stop)
Reference: ei, voi_rule, pandora_stop, fs2.

Writes results/kg/{campaigns.csv, summary.txt}.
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

RESULTS = results("kg")
LAMS = (0.1, 0.3, 1.0, 3.0, 10.0)
AGENTS = ["ei", "kg", "voi_rule", "kg_voi", "pandora_stop", "fs2"] + [f"kg_stop_{x:g}" for x in LAMS]


def build(name):
    if name.startswith("kg_stop_"):
        return make_policy("kg_stop", lam=float(name.split("_")[-1]))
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
    kgs = [a for a in m.index if a.startswith("kg_stop_")]
    best = max(kgs, key=lambda a: m.loc[a, "mean"]) if kgs else None
    pairs = [("kg", "ei", "picker: KG vs EI, both never stop"),
             ("kg_voi", "voi_rule", "picker: KG vs EI, both stop with one-step VOI"),
             ("voi_rule", best, f"reward: task commit/abandon VOI vs KG stopping at the best lam ({best}, "
                                "chosen in hindsight)"),
             ("fs2", "voi_rule", "reference: depth-2 forward search vs one-step VOI")]
    out.append("Paired differences (a - b, z):")
    for a, b, what in pairs:
        if a in m.index and b in m.index:
            d, z = paired(df, a, b)
            out.append(f"  {a} - {b}: {d:+.3f} (z {z:+.1f})   {what}")
    if best:
        out.append("\nPer-dataset best lam for kg_stop (it does not transfer if these differ): "
                   + ", ".join(f"{ds} {max(kgs, key=lambda a: m.loc[a, ds])}" for ds in dss))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    a = ap.parse_args()
    js = [(ag, ds, s) for ag in a.agents for ds in a.datasets for s in range(a.seeds)]
    js.sort(key=lambda j: j[0] != "fs2")
    with mp.Pool(os.cpu_count()) as pool:
        rows = list(pool.imap_unordered(job, js, chunksize=2))
    df = pd.DataFrame(rows).sort_values(["agent", "dataset", "seed"])
    df.to_csv(RESULTS / "campaigns.csv", index=False)
    text = summarize(df)
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
