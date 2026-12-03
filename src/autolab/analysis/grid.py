"""Run many campaigns in parallel (Keira; originally src/autolab/analysis/grid.py).

    jobs = [(dataset, TaskConfig(), "mcts", seed, {"n_sims": 200}), ...]
    df = run_grid(jobs)            # one row per campaign (autolab.sim.runner.run_episode)

Agents are looked up by name in autolab.agents.registry, in every worker process.
"""
from __future__ import annotations

import os

# one BLAS thread per worker process (set before numpy is imported)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import multiprocessing as mp  # noqa: E402
from dataclasses import asdict  # noqa: E402

import pandas as pd  # noqa: E402

from autolab.analysis.stats import paired_difference, summarize  # noqa: E402,F401  (re-exported)
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402,F401
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

POLICIES = ["ei", "mcts"]
_POOLS = {}


def _job(args):
    ds, cfg_dict, policy, seed, pkw = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    return run_episode(_POOLS[ds], TaskConfig(**cfg_dict), policy, seed, pkw)


def run_grid(jobs, workers: int | None = None) -> pd.DataFrame:
    """jobs: list of (dataset, TaskConfig, policy, seed, policy_kwargs)."""
    jobs = [(d, asdict(c), p, s, k or {}) for d, c, p, s, k in jobs]
    out = []
    with mp.Pool(workers or os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs)):
            out.append(r)
            print(f"\r{i + 1}/{len(jobs)} episodes", end="", flush=True)
    print()
    return pd.DataFrame(out)
