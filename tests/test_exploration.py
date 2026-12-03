"""Checks on the exploration pickers. Run:  python tests/test_exploration.py"""
import os
import sys
from types import SimpleNamespace


import numpy as np
from scipy.special import ndtr

from autolab.sim.runner import run_episode
from autolab.agents.exploration import PICKERS, PickerPolicy, scores

from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import TaskConfig
from autolab.agents.voi import VOIRulePolicy


def test_existing_agents_are_reproduced_exactly():
    """never_ei = GP-EI, voi_ei = the one-step rule, mcts_mcts = MCTS (same seeds, same campaigns)."""
    pairs = [("ei", {}, dict(stop="never", picker="ei")),
             ("voi_rule", {}, dict(stop="voi", picker="ei")),
             ("mcts", {"n_sims": 30}, dict(stop="mcts", picker="mcts", n_sims=30))]
    pool = load_pool("perovskite")
    for name, kw, pkw in pairs:
        for seed in (0, 1):
            a = run_episode(pool, TaskConfig(), name, seed, kw)
            b = run_episode(pool, TaskConfig(), PickerPolicy(**pkw), seed)
            assert np.isclose(a["net_utility"], b["net_utility"]) and a["n_measure"] == b["n_measure"], (name, seed)


def _state(mu, sd, measurable, n_obs=5, noise_sd=0.3):
    return SimpleNamespace(belief=SimpleNamespace(mu=np.array(mu, float), var=np.array(sd, float) ** 2,
                                                  Sigma=np.diag(np.array(sd, float) ** 2)),
                           model=SimpleNamespace(noise_var=noise_sd ** 2), obs=[None] * n_obs,
                           measurable=lambda: np.array(measurable))


def test_pickers_follow_their_definitions():
    st = _state([0.0, 0.5, 1.0], [1.0, 0.2, 0.1], [True, True, False])
    rng = np.random.default_rng(0)
    for p in PICKERS[1:]:
        assert np.isneginf(scores(st, p, rng)[2])                     # never pick an untestable candidate
    assert np.argmax(scores(st, "greedy", rng)) == 1                   # highest mean among the testable
    assert np.argmax(scores(st, "quantile", rng)) == 0                 # 0 + 1.645 > 0.5 + 0.33
    q = scores(st, "ucb1", rng)
    assert np.isclose(q[0], 0.0 + 1.0 / 0.3 * np.sqrt(np.log(5)))


def test_thompson_picks_each_candidate_with_its_probability_of_being_best():
    st = _state([0.0, 0.4], [1.0, 0.5], [True, True])
    rng = np.random.default_rng(1)
    picks = np.array([np.argmax(scores(st, "thompson", rng)) for _ in range(20_000)])
    p_second = ndtr((0.4 - 0.0) / np.sqrt(1.0 + 0.25))
    assert abs(np.mean(picks == 1) - p_second) < 0.015


def test_budget_respected():
    cfg = TaskConfig(budget=0.1)
    for p in PICKERS:
        r = run_episode(load_pool("p3ht"), cfg, PickerPolicy(**{"stop": "never", "picker": p}), 0)
        assert r["spend"] <= cfg.budget + 1e-9 and r["n_measure"] == 10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
