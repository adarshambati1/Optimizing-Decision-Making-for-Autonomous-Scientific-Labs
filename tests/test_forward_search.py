"""Checks on belief-space forward search. Run:  python tests/test_forward_search.py"""
import os
import sys


import numpy as np

from autolab.sim.runner import run_episode
from autolab.agents.online.forward_search import ForwardSearch, ForwardSearchPolicy

from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig
from autolab.agents.voi import VOIRulePolicy


def test_depth_one_with_ei_picker_is_the_one_step_rule():
    """Same decisions, so the same campaigns, as Adarsh's VOIRulePolicy (n_top = 8)."""
    for ds in ("p3ht", "perovskite"):
        pool = load_pool(ds)
        for seed in range(4):
            a = run_episode(pool, TaskConfig(), "voi_rule", seed)
            b = run_episode(pool, TaskConfig(), ForwardSearchPolicy(**{"depth": 1, "n_actions": 8, "picker": "ei", "working_set": 10_000}), seed)
            assert np.isclose(a["net_utility"], b["net_utility"]) and a["n_measure"] == b["n_measure"], (ds, seed)


def test_deeper_search_never_values_a_belief_lower():
    """Stopping is always available, so U_d(b) >= U_{d-1}(b) >= V_stop(b)."""
    pool = load_pool("crossed_barrel")
    task = LabTask(pool, TaskConfig())
    rng = np.random.default_rng(0)
    for trial in range(3):
        state = AgentState(pool.X, AgentModel.from_task(task), np.random.default_rng(trial))
        for k in rng.choice(pool.K, 6, replace=False):
            state.observe(int(k), *task.measure(int(k), rng))
        S = ForwardSearchPolicy().working_set(state)
        mu, Sig, av = state.belief.mu[S], state.belief.Sigma[np.ix_(S, S)], state.measurable()[S]
        fs = ForwardSearch(state.model, n_actions=4)
        u = [fs.value(mu, Sig, av, d) for d in range(3)]
        assert u[0] <= u[1] + 1e-12 <= u[2] + 2e-12, u


def test_policies_respect_the_budget():
    cfg = TaskConfig(budget=0.1)
    for depth in (1, 2, 3):
        r = run_episode(load_pool("p3ht"), cfg, ForwardSearchPolicy(**{"depth": depth, "n_actions": 3}), 0)
        assert r["spend"] <= cfg.budget + 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
