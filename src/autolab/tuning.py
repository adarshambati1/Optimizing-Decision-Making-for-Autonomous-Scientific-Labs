"""The cross-entropy method (ADM 10.4) and MCTS's tunable settings (originally antonio_tests/tuning/cem.py).

    cross_entropy(score_batch, mu, Sigma, k_max, m, m_elite, rng)   algorithm 10.4
    PARAMS / DEFAULT / to_params / to_z                             MCTS's six settings, in log space
    make_policy(params)                                             MCTS (200 simulations) with those settings
    campaigns_for(kind, it, n, seed0)                               an iteration's training campaigns

Runner: experiments/tune_mcts.py.
"""
from __future__ import annotations

import numpy as np

from autolab.agents.mcts import BeliefMCTS
from autolab.agents.wrappers import PlanningCost
from autolab.sim.datasets import DATASETS

PARAMS = {  # name: (default, low, high, integer?)
    "c_ucb": (0.5, 0.05, 5.0, False),
    "kappa": (2.0, 0.5, 4.0, False),
    "n_measure": (6, 2, 12, True),
    "max_depth": (6, 2, 10, True),
    "min_visits": (5, 1, 20, True),
    "lam": (1.0, 0.25, 4.0, False),
}
NAMES = list(PARAMS)
DEFAULT = {k: v[0] for k, v in PARAMS.items()}


def to_params(z: np.ndarray) -> dict:
    """Search space (log of each setting) -> clipped, rounded settings."""
    out = {}
    for zi, (k, (_, lo, hi, integer)) in zip(z, PARAMS.items()):
        v = float(np.clip(np.exp(zi), lo, hi))
        out[k] = int(round(v)) if integer else v
    return out


def to_z(params: dict) -> np.ndarray:
    return np.log(np.array([float(params[k]) for k in NAMES]))


def make_policy(params: dict):
    p = dict(params)
    lam = p.pop("lam")
    return PlanningCost(BeliefMCTS(n_sims=200, **p), lam)


def campaigns_for(kind: str, it: int, n: int, seed0: int, datasets=None) -> list:
    """The iteration's campaigns: (kind, seed, dataset), shared by every sample in the iteration.

    Real campaigns rotate over `datasets` (default: every dataset in the study)."""
    base = seed0 + 1000 * it
    if kind == "synthetic":
        return [(kind, base + j, None) for j in range(n)]
    ds = list(DATASETS if datasets is None else datasets)
    return [(kind, base + j, ds[j % len(ds)]) for j in range(n)]


def cross_entropy(score_batch, mu, Sigma, k_max: int, m: int, m_elite: int, rng, log=None):
    """Algorithm 10.4: sample m points from N(mu, Sigma), score them, refit to the m_elite best.

    score_batch(Z, iteration) -> scores (higher is better). The current mean is always
    scored as sample 0. The refit is the maximum-likelihood Gaussian of the elites
    (plus a small floor on the covariance so it stays positive definite).
    """
    for it in range(k_max):
        Z = rng.multivariate_normal(mu, Sigma, size=m)
        Z[0] = mu
        score = np.asarray(score_batch(Z, it), float)
        elite = np.argsort(-score)[:m_elite]
        if log is not None:
            log(it, Z, score, elite)
        mu = Z[elite].mean(0)
        Sigma = np.cov(Z[elite].T) + 1e-4 * np.eye(len(mu))
    return mu, Sigma
