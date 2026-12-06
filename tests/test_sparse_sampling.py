"""Checks on belief-space sparse sampling. Run:  python tests/test_sparse_sampling.py"""
import os
import sys
from dataclasses import replace


import numpy as np

from autolab.sim.runner import run_episode
from autolab.agents.online.forward_search import ForwardSearch, ForwardSearchPolicy
from autolab.agents.online.sparse_sampling import SparseSampling, SparseSamplingPolicy

from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig


def _belief(ds="crossed_barrel", n_obs=6, seed=0):
    pool = load_pool(ds)
    task = LabTask(pool, TaskConfig())
    rng = np.random.default_rng(seed)
    state = AgentState(pool.X, AgentModel.from_task(task), np.random.default_rng(seed))
    for k in rng.choice(pool.K, n_obs, replace=False):
        state.observe(int(k), *task.measure(int(k), rng))
    S = ForwardSearchPolicy().working_set(state)
    return state, state.belief.mu[S], state.belief.Sigma[np.ix_(S, S)], state.measurable()[S]


def test_many_samples_converge_to_forward_search():
    """No outliers + many samples: sampled expectations match the exact quadrature."""
    for seed in range(3):
        state, mu, Sig, av = _belief(seed=seed)
        m = replace(state.model, outlier_prob=0.0)
        fs = ForwardSearch(m, n_actions=3)
        ss = SparseSampling(m, np.random.default_rng(seed), n_samples=40_000, n_actions=3)
        for k in fs.actions(mu, Sig, av):
            a, b = fs.q(mu, Sig, av, int(k), 1), ss.q(mu, Sig, av, int(k), 1)
            assert abs(a - b) < 5e-3, (seed, k, a, b)   # Monte Carlo error; 3e-3 was ~2 SE


def test_same_seed_same_campaign():
    pool = load_pool("p3ht")
    a = run_episode(pool, TaskConfig(), SparseSamplingPolicy(**{"depth": 2, "n_samples": 4}), 3)
    b = run_episode(pool, TaskConfig(), SparseSamplingPolicy(**{"depth": 2, "n_samples": 4}), 3)
    assert a["net_utility"] == b["net_utility"] and a["n_measure"] == b["n_measure"]
    cfg = TaskConfig(budget=0.1)
    for depth in (1, 2, 3):
        r = run_episode(pool, cfg, SparseSamplingPolicy(**{"depth": depth, "n_samples": 3, "n_actions": 3}), 0)
        assert r["spend"] <= cfg.budget + 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
