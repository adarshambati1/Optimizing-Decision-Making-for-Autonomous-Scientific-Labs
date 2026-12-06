"""Made-up candidate pools drawn from a GP prior (originally autolab/agents/gate.py).

Used to train and diagnose learned policies without touching the three real datasets.
"""
from __future__ import annotations

import numpy as np

from autolab.sim.datasets import Pool
from autolab.sim.gp import gaussian_kernel


def synthetic_pool(rng: np.random.Generator, hard: bool = False) -> Pool:
    """A made-up materials pool: random recipes, objective drawn from a GP prior.

    easy: smooth objective, moderate noise. Winners are nearly always findable.
    hard: also includes rough objectives, objectives that are partly unrelated
          to the recipe (so the GP cannot predict them), smaller pools and
          noisier measurements. Some of these campaigns are hopeless, which is
          what gives the gate a reason to learn to give up.
    """
    K = int(rng.integers(60 if hard else 80, 301))
    d = int(rng.integers(3, 6))
    X = rng.random((K, d))
    ls = np.exp(rng.uniform(np.log(0.08 if hard else 0.15), np.log(0.8), d))
    C = gaussian_kernel(X, X, ls, 1.0)
    C[np.diag_indices_from(C)] += 1e-6
    f = np.linalg.cholesky(C) @ rng.standard_normal(K)
    if hard:   # fraction of the objective's variance that has no structure in X
        nu = rng.uniform(0.0, 0.7)
        f = np.sqrt(1 - nu) * (f - f.mean()) / f.std() + np.sqrt(nu) * rng.standard_normal(K)
    mu, sd = f.mean(), f.std()
    return Pool(name="synthetic", X=X, f=(f - mu) / sd,
                replicate_sd=float(rng.uniform(0.15, 0.9 if hard else 0.55)),
                n_replicates=np.ones(K, int), feature_names=[f"x{i + 1}" for i in range(d)],
                f_mean=float(mu), f_std=float(sd))
