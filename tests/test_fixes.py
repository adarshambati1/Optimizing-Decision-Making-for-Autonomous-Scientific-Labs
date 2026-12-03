"""Regression tests for the issues found in review of the reorganization.

Run:  python tests/test_fixes.py
"""
import os
import pickle
import tempfile

import numpy as np

from autolab.agents.registry import make_policy
from autolab.agents.voi import VOIRulePolicy
from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import AgentModel, LabTask, TaskConfig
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


def test_models_saved_before_the_reorganization_still_load():
    from autolab.agents.offline_solvers.abstraction import DiscretePOMDP, params_from_model
    from autolab.agents.offline_solvers.solvers import sample_beliefs, solve
    from autolab.agents.offline_solvers.storage import check_models, load_model

    m = AgentModel.from_task(LabTask(load_pool("p3ht"), TaskConfig()))
    P = DiscretePOMDP(params_from_model(m, n_slots=2, horizon=3))
    vf, _ = solve(P, "triangulated", tri_m=2)                    # uses all three moved modules
    blob = pickle.dumps((P.p, vf), protocol=0)                   # text protocol: module names are plain text
    for new, old in [(b"autolab.agents.offline_solvers.abstraction", b"abstraction"),
                     (b"autolab.agents.offline_solvers.solvers", b"solvers"),
                     (b"autolab.agents.offline_solvers.triangulation", b"triangulation")]:
        assert new in blob
        blob = blob.replace(b"c" + new + b"\n", b"c" + old + b"\n")
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as fh:
        fh.write(blob)                                           # exactly what an old-layout pickle looks like
    try:
        try:
            pickle.load(open(fh.name, "rb"))
            raise AssertionError("plain pickle should not find the old module names")
        except ModuleNotFoundError:
            pass
        params, vf2 = load_model(fh.name)
        B = sample_beliefs(P, 10, np.random.default_rng(0))
        assert np.array_equal(vf.values(B), vf2.values(B))
        check_models([fh.name], regenerate="(unused)")            # readable: no exit
        try:
            check_models([fh.name + ".missing"], regenerate="python experiments/offline_solvers_solve.py")
            raise AssertionError("a missing model should stop the run")
        except SystemExit as e:
            assert "offline_solvers_solve.py" in str(e)
    finally:
        os.unlink(fh.name)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
