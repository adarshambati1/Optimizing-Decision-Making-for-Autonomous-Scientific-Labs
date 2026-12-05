"""The information audit's recording proxy must not change what an agent does.

Run:  python tests/test_information_audit.py
"""
import importlib.util
from pathlib import Path

import numpy as np

from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import TaskConfig
from autolab.sim.runner import run_episode

_spec = importlib.util.spec_from_file_location(
    "information_audit", Path(__file__).resolve().parents[1] / "experiments" / "information_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
CAT = audit.catalogue()  # autolab.agents.catalogue
KEEP = ("dataset", "seed", "net_utility", "n_measure", "committed", "hit_target")


class _Recorder(audit.Policy):
    """Keeps an agent's decisions without wrapping its state (the plain run to compare against)."""

    def __init__(self, inner):
        self.inner, self.name, self.trace = inner, getattr(inner, "name", "policy"), []

    def reset(self, rng):
        self.inner.reset(rng)

    def act(self, state):
        a = self.inner.act(state)
        self.trace.append(tuple(int(x) if isinstance(x, (np.integer, int)) else x for x in a))
        return a


def _same_with_and_without_proxy(name, ds="p3ht", seed=0):
    pool, cfg = load_pool(ds), TaskConfig()
    recorder = _Recorder(CAT[name].build(ds))
    plain = run_episode(pool, cfg, recorder, seed)
    wrapped = audit.Audited(CAT[name].build(ds))
    logged = run_episode(pool, cfg, wrapped, seed)
    assert recorder.trace == wrapped.trace, name                      # the same decision at every step
    assert {k: plain[k] for k in KEEP} == {k: logged[k] for k in KEEP}, name
    return wrapped


def test_proxy_changes_no_decision():
    # one per kind of agent, including the tuned-MCTS wrapper that copies and restores state.model
    for name in ["ei", "voi_rule", "fs2", "gate_hard_voi", "learned_bc_mcts", "mcts_cem_synthetic"]:
        _same_with_and_without_proxy(name)


def test_reads_are_recorded():
    assert "model.cost" not in _same_with_and_without_proxy("ei").reads           # GP-EI ignores cost
    assert "model.cost" in _same_with_and_without_proxy("voi_rule").reads
    assert "model.outlier_prob" in _same_with_and_without_proxy("ss2").reads      # sparse sampling models outliers


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
