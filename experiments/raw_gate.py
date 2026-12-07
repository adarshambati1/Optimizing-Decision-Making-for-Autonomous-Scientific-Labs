"""Train and benchmark the raw learned gate (no utility-derived inputs). A side experiment:
the agent is not in the catalogue, so no other study includes it.

    AUTOLAB_RESULTS=/tmp/rg python experiments/raw_gate.py \\
        --leaderboard results_fail05/leaderboard/campaigns.csv              # train + 250-seed benchmark
    python experiments/raw_gate.py --iters 2 --batch 28 --seeds 2           # smoke run
    python experiments/raw_gate.py --eval-only                              # benchmark saved weights

The saved run (raw_learned_gate/results_fail05/) used the 5% failure rate of results_fail05/,
i.e. TaskConfig.fail_prob = 0.05, which also sets the failure rate of the training labs.

Training: policy gradient (likelihood ratio, reward-to-go, baseline; ADM 11.3-11.5) with Adam
steps on synthetic GP labs (hard pools, as the learned gate's best version). Benchmark: the
4 real datasets x paired seeds, default task, compared with the leaderboard's GP-EI, one-step
VOI rule and learned gates on the same seeds (read from results/<...>/leaderboard).

Also plays raw_gate, voi_rule and GP-EI on held-out synthetic labs (the training distribution),
to tell a training failure from a transfer failure.

Writes results/raw_gate/{weights.json, training_curve.csv, campaigns.csv, summary.txt}.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.agents.raw_gate import (RawGatePolicy, from_lists, gradient, init_params, rollout,  # noqa: E402
                                     to_lists)
from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

RESULTS = results("raw_gate")
REFERENCE = ["ei", "voi_rule", "gate_hard", "gate_hard_voi"]


def train(a) -> dict:
    params = init_params(np.random.default_rng(a.seed))
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(x) for k, x in params.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    curve, tail = [], []
    with mp.Pool(os.cpu_count()) as pool:
        for it in range(a.iters):
            seeds = [7_000_000 * (a.seed + 1) + it * a.batch + j for j in range(a.batch)]
            batch = pool.map(rollout, [(to_lists(params), s, True) for s in seeds])
            ret = np.array([ep["ret"] for ep in batch])
            n = np.array([ep["n"] for ep in batch])
            g = gradient(params, batch)
            lr = a.lr0 * (a.lr1 / a.lr0) ** (it / max(1, a.iters - 1))
            for k in params:                       # Adam, gradient ASCENT
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                mh, vh = m[k] / (1 - b1 ** (it + 1)), v[k] / (1 - b2 ** (it + 1))
                params[k] = params[k] + lr * mh / (np.sqrt(vh) + eps)
            curve.append(dict(iter=it, mean_return=ret.mean(), se=ret.std(ddof=1) / len(ret) ** 0.5,
                              mean_experiments=n.mean(), lr=lr))
            print(f"iter {it:3d}  return {ret.mean():+.3f} +- {curve[-1]['se']:.3f}  "
                  f"experiments {n.mean():5.1f}  lr {lr:.4f}", flush=True)
            if it >= a.iters - 10:
                tail.append({k: x.copy() for k, x in params.items()})
    params = {k: np.mean([t[k] for t in tail], axis=0) for k in params}   # average the last iterates
    pd.DataFrame(curve).to_csv(RESULTS / "training_curve.csv", index=False)
    (RESULTS / "weights.json").write_text(json.dumps(dict(params=to_lists(params), iters=a.iters, batch=a.batch,
                                                          seed=a.seed, pools="hard")))
    return params


_POOLS: dict = {}
_PARAMS: dict = {}


def job(args):
    ds, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    r = run_episode(_POOLS[ds], TaskConfig(), RawGatePolicy(_PARAMS["p"]), seed)
    return dict(agent="raw_gate", dataset=ds, seed=seed, net_utility=r["net_utility"],
                n_measure=r["n_measure"], hit_target=r["hit_target"], committed=r["committed"])


def _init(p):
    _PARAMS["p"] = p


def benchmark(params, seeds: int) -> pd.DataFrame:
    js = [(ds, s) for ds in DATASETS for s in range(seeds)]
    with mp.Pool(os.cpu_count(), initializer=_init, initargs=(to_lists(params),)) as pool:
        rows = pool.map(job, js, chunksize=4)
    return pd.DataFrame(rows)


def _synth_job(s):
    from autolab.agents.registry import make_policy
    from autolab.sim.synthetic import synthetic_pool
    pool = synthetic_pool(np.random.default_rng([9_000_000 + s, 0]), True)   # unseen in training
    out = {}
    for n, pol in [("voi_rule", make_policy("voi_rule")), ("raw_gate", RawGatePolicy(_PARAMS["p"])),
                   ("ei", make_policy("ei"))]:
        out[n] = run_episode(pool, TaskConfig(), pol, s)["net_utility"]
    return out


def synthetic_check(params, n: int) -> str:
    """The same agents on n held-out synthetic labs from the training distribution: separates
    'training failed' (raw_gate below voi_rule here too) from 'does not transfer' (above it here)."""
    with mp.Pool(os.cpu_count(), initializer=_init, initargs=(to_lists(params),)) as pool:
        r = pd.DataFrame(pool.map(_synth_job, range(n)))
    out = [f"\nHeld-out synthetic labs (hard pools, {n} labs never used in training), mean net utility:"]
    out += [f"  {c:9s} {r[c].mean():+.3f} (se {r[c].std(ddof=1) / np.sqrt(n):.3f})" for c in r]
    d = r.raw_gate - r.voi_rule
    out.append(f"  raw_gate - voi_rule {d.mean():+.3f} (z {d.mean() / (d.std(ddof=1) / np.sqrt(n)):+.1f})")
    return "\n".join(out) + "\n"


def summarize(df: pd.DataFrame, lb) -> str:
    ref = pd.read_csv(lb)
    ref = ref[ref.agent.isin(REFERENCE) & ref.seed.isin(df.seed.unique())]
    allc = pd.concat([ref[df.columns.intersection(ref.columns)], df])
    m = allc.groupby(["agent", "dataset"]).net_utility.mean().unstack()[list(DATASETS)]
    m["mean"] = m.mean(axis=1)
    m["experiments"] = allc.groupby("agent").n_measure.mean()
    m = m.sort_values("mean", ascending=False)
    piv = allc.pivot_table(index=["dataset", "seed"], columns="agent", values="net_utility")
    from pathlib import Path
    src = "/".join(Path(lb).resolve().parts[-3:])          # e.g. results_fail10/leaderboard/campaigns.csv
    out = [f"Default task, {df.seed.nunique()} paired seeds x 4 datasets. Reference agents from {src}.\n",
           m.to_string(float_format=lambda x: f"{x:.3f}"), "", "Paired differences (raw_gate - other):"]
    for b in REFERENCE:
        if b in piv:
            d = (piv["raw_gate"] - piv[b]).groupby(level="seed").mean()
            out.append(f"  raw_gate - {b:14s} {d.mean():+.3f} (z {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):+.1f})")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--batch", type=int, default=280)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--lr1", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=250, help="benchmark seeds per dataset")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--synthetic", type=int, default=1000, help="held-out synthetic labs for the transfer check")
    ap.add_argument("--leaderboard", default=str(results("leaderboard") / "campaigns.csv"),
                    help="campaigns.csv of the reference agents (read only)")
    a = ap.parse_args()
    if a.eval_only:
        params = from_lists(json.loads((RESULTS / "weights.json").read_text())["params"])
    else:
        params = train(a)
    df = benchmark(params, a.seeds)
    df.to_csv(RESULTS / "campaigns.csv", index=False)
    text = summarize(df, a.leaderboard) + synthetic_check(params, a.synthetic)
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
