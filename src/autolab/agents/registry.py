"""Every agent in the project, by name: make_policy(name, **kwargs) -> a Policy.

This is the one place agents are registered. The episode runner
(autolab.sim.runner.run_episode) and the parallel grid (autolab.analysis.grid)
look names up here, in every worker process, so no script needs to patch anything.

    ei, mcts                      the GP-EI baseline and MCTS (kwargs passed through)
    voi_rule                      the one-step value-of-information rule
    pandora_stop                  cost-aware stopping from Pandora's Box (Xie et al. 2025), GP-EI picks
    kg, kg_voi, kg_stop           knowledge gradient (Frazier et al. 2009): KG picks; never stops /
                                  one-step VOI stops / stops when lam * KG <= cost (lam=...)
    ucb_lcb                       regret-bound stopping (Makarova et al. 2022), GP-EI picks; stops when
                                  max UCB - max tested LCB <= c * noise sd (c=...)
    gate*                         the learned stopping gate (theta=..., e.g. gate_hard_voi)
    fs*, ss*, bb*                 online planners, bb = branch and bound (ONLINE_PLANNERS below; kwargs
                                  override the preset, e.g. make_policy("ss2", n_samples=100))
    <stop>_<picker>               exploration: stop in never/voi/mcts, picker in
                                  ei/greedy/quantile/ucb1/thompson/mcts (e.g. voi_thompson);
                                  kwargs: n_sims (MCTS stopping), alpha (quantile), c (UCB1)

Settings are never dropped silently: an override is applied, and an argument an agent
cannot use raises TypeError when the agent is built.

Sunsetted (code in sunsetted_models/, no longer registered): the LLM agent, DESPOT (ds*),
gap search (gs*), the offline POMDP solvers (pomdp_*) and the offline-RL agents (learned_*, model_*).
"""
from __future__ import annotations

ONLINE_PLANNERS = {
    "fs1": ("fs", {"depth": 1}), "fs2": ("fs", {"depth": 2}), "fs3": ("fs", {"depth": 3}),
    "fs2_ei": ("fs", {"depth": 2, "picker": "ei"}), "fs3_ei": ("fs", {"depth": 3, "picker": "ei"}),
    "ss2": ("ss", {"depth": 2, "n_samples": 10}), "ss3": ("ss", {"depth": 3, "n_samples": 5}),
    "ss2_ei": ("ss", {"depth": 2, "n_samples": 10, "picker": "ei"}),
    "ss3_ei": ("ss", {"depth": 3, "n_samples": 5, "picker": "ei"}),
    "ss2_m3": ("ss", {"depth": 2, "n_samples": 3}),
    "bb2": ("bb", {"depth": 2}), "bb3": ("bb", {"depth": 3}),
}


PICKER_SETTINGS = {"n_sims", "alpha", "c"}


def _online(kind):
    if kind == "fs":
        from autolab.agents.online.forward_search import ForwardSearchPolicy as P
    elif kind == "ss":
        from autolab.agents.online.sparse_sampling import SparseSamplingPolicy as P
    elif kind == "bb":
        from autolab.agents.online.branch_and_bound import BranchAndBoundPolicy as P
    else:
        raise ValueError(f"unknown online planner kind {kind!r}")
    return P


def make_policy(name: str, **kw):
    if name == "ei":
        from autolab.agents.baselines import EIPolicy
        return EIPolicy(**kw)
    if name == "mcts":
        from autolab.agents.mcts import BeliefMCTS
        return BeliefMCTS(**kw)
    if name == "voi_rule":
        from autolab.agents.voi import VOIRulePolicy
        if kw:
            raise TypeError(f"voi_rule takes no settings, got {sorted(kw)}")
        return VOIRulePolicy()
    if name == "pandora_stop":
        from autolab.agents.pandora import PandoraStopPolicy
        if kw:
            raise TypeError(f"pandora_stop takes no settings, got {sorted(kw)}")
        return PandoraStopPolicy()
    if name in ("kg", "kg_voi"):
        from autolab.agents.kg import KGPolicy, KGVOIPolicy
        if kw:
            raise TypeError(f"{name} takes no settings, got {sorted(kw)}")
        return KGPolicy() if name == "kg" else KGVOIPolicy()
    if name == "kg_stop":
        from autolab.agents.kg import KGStopPolicy
        return KGStopPolicy(**kw)
    if name == "ucb_lcb":
        from autolab.agents.ucb_lcb import UCBLCBStopPolicy
        return UCBLCBStopPolicy(**kw)
    if name in ONLINE_PLANNERS:
        kind, base = ONLINE_PLANNERS[name]
        return _online(kind)(**{**base, **kw})          # unknown keys raise TypeError in the constructor
    if name.startswith("gate"):
        from autolab.agents.gate import GatePolicy
        return GatePolicy(**kw)
    stop, _, picker = name.partition("_")
    from autolab.agents.exploration import STOPS, PickerPolicy
    if stop in STOPS and picker:
        bad = set(kw) - PICKER_SETTINGS
        if bad:
            raise TypeError(f"{name} does not take {sorted(bad)}; allowed: {sorted(PICKER_SETTINGS)}")
        return PickerPolicy(stop=stop, picker=picker, **kw)
    raise ValueError(f"unknown agent: {name}")
