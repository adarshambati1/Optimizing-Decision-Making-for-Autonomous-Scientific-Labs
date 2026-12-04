"""The information audit's recording proxy must not change what an agent does.

Run:  python tests/test_information_audit.py
"""
import importlib.util
from pathlib import Path

from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import TaskConfig
from autolab.sim.runner import run_episode

_spec = importlib.util.spec_from_file_location(
    "information_audit", Path(__file__).resolve().parents[1] / "experiments" / "information_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
CAT = audit.catalogue()  # autolab.agents.catalogue
KEEP = ("dataset", "seed", "net_utility", "n_measure", "committed", "hit_target")


def _same_with_and_without_proxy(name, ds="p3ht", seed=0):
    pool, cfg = load_pool(ds), TaskConfig()
    plain = run_episode(pool, cfg, CAT[name].build(ds), seed)
    wrapped = audit.Audited(CAT[name].build(ds))
    logged = run_episode(pool, cfg, wrapped, seed)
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
