"""Regression tests for the issues found in review of the reorganization.

Run:  python tests/test_fixes.py
"""

import numpy as np

from autolab.agents.registry import make_policy
from autolab.agents.voi import VOIRulePolicy
from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import TaskConfig
from autolab.sim.runner import run_episode


def test_registry_applies_overrides_on_top_of_presets():
    assert make_policy("ss2").n_samples == 10                     # the preset
    assert make_policy("ss2", n_samples=100).n_samples == 100     # an override wins
    assert make_policy("ss2", n_samples=100).depth == 2           # the rest of the preset stays
    assert make_policy("fs2", depth=5).depth == 5
    assert make_policy("mcts_ei", n_sims=9)._mcts.n_sims == 9
    assert make_policy("voi_quantile", alpha=0.8).kw == {"alpha": 0.8}


def test_registry_rejects_settings_an_agent_cannot_use():
    for name, kw in [("voi_rule", {"foo": 1}), ("ss2", {"n_sims": 5}), ("voi_thompson", {"depth": 2})]:
        try:
            make_policy(name, **kw)
        except TypeError:
            continue
        raise AssertionError(f"{name} accepted {kw}")


def test_zero_oracle_value_gives_nan_not_a_crash():
    """Commit cost == payoff: even an all-knowing agent earns 0, so frac_oracle is undefined."""
    pool, cfg = load_pool("p3ht"), TaskConfig(commit_cost=1.0)
    r = run_episode(pool, cfg, VOIRulePolicy(), 0)
    assert np.isnan(r["frac_oracle"]) and np.isfinite(r["net_utility"])
    assert np.isclose(r["net_utility"], -0.03)                    # what the old robustness runner returned


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
