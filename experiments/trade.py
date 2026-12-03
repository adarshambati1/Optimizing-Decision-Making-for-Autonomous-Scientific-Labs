"""Trade analysis (ADM section 14.4): experiment spend vs. success, and the Pareto frontier.

    python experiments/trade.py --seeds 100

Section 14.4: vary one parameter of a policy at a time to trace a trade-off curve
between two competing metrics, then keep the policies no other policy beats on
both (Pareto optimal). The two metrics here:

    experiments run                       (cost; fewer is better)
    P(committed candidate meets spec)     (success; abandoning counts as a miss)

One knob per agent family:

    ei_B{n}       GP-EI with a fixed budget of n experiments after the 3 initial ones;
                  n = 47 is GP-EI as everywhere else
    voi_L{x}      the one-step rule, planning as if each experiment cost x times its real cost
    fs2_L{x}      depth-2 forward search (GP-EI picks), same planning-cost multiplier
    mcts_L{x}     MCTS, same planning-cost multiplier
    gate_T{t}     Adarsh's gate (hard_voi), continue iff P(continue) > t (t = 0.5 as deployed)

The planning-cost multiplier changes only what the planner believes: it sees cost
x c and a budget rescaled so it can still afford exactly the experiments the real
budget allows. Real costs and budget are unchanged. x = 1 is the agent as
everywhere else (the tests check this).

Writes results/trade.csv and results/trade_summary.txt.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402

import pandas as pd  # noqa: E402

from autolab.analysis.stats import pareto  # noqa: E402
from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.studies.robustness import run_mismatched  # noqa: E402
from autolab.studies.trade import make, policy_names  # noqa: E402

RESULTS = str(results("validation"))

_POOLS: dict = {}


def job(args):
    ds, name, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    r = run_mismatched(_POOLS[ds], TaskConfig(), TaskConfig(), make(name), seed)
    fam, knob = name.split("_", 1)
    return dict(dataset=ds, policy=name, family=fam, knob=float(knob[1:]), seed=seed, **r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    jobs = [(ds, p, s) for ds in a.datasets for p in policy_names() for s in range(a.seeds)]
    jobs.sort(key=lambda j: not j[1].startswith("mcts"))
    out = []
    with mp.Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            out.append(r)
            if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                print(f"\r{i + 1}/{len(jobs)} campaigns", end="", flush=True)
    print()
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, "trade.csv"), index=False)

    g = df.groupby(["dataset", "family", "knob", "policy"])
    s = g.agg(experiments=("n_measure", "mean"), hit=("hit_target", "mean"), abandon=("committed", lambda c: 1 - c.mean()),
              net_utility=("net_utility", "mean"), net_se=("net_utility", "sem")).reset_index()
    s["pareto"] = False
    for ds, d in s.groupby("dataset"):
        s.loc[d.index, "pareto"] = pareto(d.rename(columns={"experiments": "n_measure", "hit": "hit_target"})).to_numpy()
    s.to_csv(os.path.join(RESULTS, "trade_points.csv"), index=False)
    fmt = lambda v: f"{v:.3f}"
    text = f"{a.seeds} paired seeds per point. pareto = not beaten on both fewer experiments and higher hit rate.\n"
    for ds, d in s.groupby("dataset"):
        text += f"\n=== {ds}\n" + d.drop(columns="dataset").sort_values(["family", "knob"]) \
            .to_string(index=False, float_format=fmt) + "\n"
    with open(os.path.join(RESULTS, "trade_summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
