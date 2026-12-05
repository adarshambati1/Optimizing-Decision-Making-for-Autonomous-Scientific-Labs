"""Branch and bound returns exactly what forward search returns, with fewer nodes.

    python tests/test_branch_and_bound.py
"""
from __future__ import annotations

import numpy as np

from autolab.agents.online.branch_and_bound import BranchAndBound, BranchAndBoundPolicy
from autolab.agents.online.forward_search import ForwardSearch, ForwardSearchPolicy
from autolab.sim.datasets import load_pool
from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig
from autolab.sim.runner import run_episode


def states(ds="p3ht", n=12, steps=(3, 6, 10), cfg=TaskConfig()):
    """Belief states along GP-EI campaigns, at a few points in each campaign."""
    from autolab.agents.baselines import EIPolicy
    pool, task = load_pool(ds), LabTask(load_pool(ds), cfg)
    out = []
    for seed in range(n):
        st = AgentState(pool.X, AgentModel.from_task(task), np.random.default_rng([seed, 4]))
        rng, ei = np.random.default_rng([seed, 1]), EIPolicy()
        for k in np.random.default_rng([seed, 2]).choice(pool.K, size=cfg.n_init, replace=False):
            st.observe(int(k), *task.measure(int(k), rng))
        for t in range(max(steps)):
            if t + cfg.n_init in steps:
                out.append(st)
                st = _copy(st)
            st.observe(ei.act(st)[1], *task.measure(ei.act(st)[1], rng))
    return out


def _copy(st):
    import copy
    return copy.deepcopy(st)


def test_values_match_forward_search():
    worst = 0.0
    for ds in ("p3ht", "perovskite", "crossed_barrel", "agnp"):
        for st in states(ds, n=6):
            pol = ForwardSearchPolicy(depth=2)
            S = pol.working_set(st)
            mu, Sig, av = st.belief.mu[S], st.belief.Sigma[np.ix_(S, S)], st.measurable()[S]
            fs, bb = ForwardSearch(st.model, 5), BranchAndBound(st.model, 5)
            for d in (1, 2):
                worst = max(worst, abs(fs.value(mu, Sig, av, d) - bb.value(mu, Sig, av, d)))
    assert worst < 1e-6, worst


def test_same_campaigns_as_forward_search_fewer_nodes():
    nodes_fs = nodes_bb = pruned = 0
    for ds in ("p3ht", "perovskite"):
        pool = load_pool(ds)
        for seed in range(4):
            fs, bb = ForwardSearchPolicy(depth=2), BranchAndBoundPolicy(depth=2)
            a = run_episode(pool, TaskConfig(), fs, seed)
            b = run_episode(pool, TaskConfig(), bb, seed)
            assert (a["net_utility"], a["n_measure"]) == (b["net_utility"], b["n_measure"]), (ds, seed)
            nodes_fs, nodes_bb, pruned = nodes_fs + fs.nodes, nodes_bb + bb.nodes, pruned + bb.pruned
    assert nodes_bb <= nodes_fs and pruned > 0, (nodes_fs, nodes_bb, pruned)
    print(f"   forward search {nodes_fs} nodes, branch and bound {nodes_bb} ({pruned} branches pruned)")


def test_upper_bound_holds():
    """U_hi(b) >= every depth-2 search value, at every sampled state."""
    for st in states("crossed_barrel", n=6):
        pol = ForwardSearchPolicy(depth=2)
        S = pol.working_set(st)
        mu, Sig, av = st.belief.mu[S], st.belief.Sigma[np.ix_(S, S)], st.measurable()[S]
        bb = BranchAndBound(st.model, 5)
        assert ForwardSearch(st.model, 5).value(mu, Sig, av, 2) <= bb.upper(mu, np.diag(Sig)) + 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
