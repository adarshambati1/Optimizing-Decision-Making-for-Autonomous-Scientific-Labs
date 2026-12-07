"""Checks on the raw-belief learned gate. Run:  python -m pytest tests/test_raw_gate.py"""
import numpy as np

from autolab.agents.raw_gate import (N_IN, RawGatePolicy, features, grad_logit, init_params, logit,
                                     rollout, to_lists)
from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import TaskConfig
from autolab.sim.runner import run_episode


def test_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    p = init_params(rng)
    p["w2"] = rng.normal(0, 1, p["w2"].shape)
    x = rng.normal(0, 1, N_IN)
    g = grad_logit(p, x)
    for k in p:
        flat = p[k].reshape(-1)
        for i in range(min(5, flat.size)):
            q = {kk: vv.copy() for kk, vv in p.items()}
            q[k].reshape(-1)[i] += 1e-6
            num = (logit(q, x)[0] - logit(p, x)[0]) / 1e-6
            assert abs(num - g[k].reshape(-1)[i]) < 1e-4, (k, i)


def test_inputs_use_no_payoff_or_costs():
    """Changing the payoff and the costs must not change what the gate sees."""
    pool = load_pool("p3ht")
    seen = []

    class Spy(RawGatePolicy):
        def act(self, state):
            seen.append(features(state))
            return super().act(state)

    p = to_lists(init_params(np.random.default_rng(1)))
    run_episode(pool, TaskConfig(), Spy(p), 0)
    a = list(seen)
    seen.clear()
    run_episode(pool, TaskConfig(payoff=2.0, commit_cost=0.3), Spy(p), 0)
    n = min(len(a), len(seen))
    assert n > 0 and all(np.allclose(x, y) for x, y in zip(a[:n], seen[:n]))


def test_rollout_shapes():
    ep = rollout((to_lists(init_params(np.random.default_rng(2))), 5, True))
    assert ep["x"].shape == (len(ep["a"]), N_IN) and len(ep["rtg"]) == len(ep["a"]) == len(ep["base"])
