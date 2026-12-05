"""Every agent in the project, by name: make_policy(name, **kwargs) -> a Policy.

This is the one place agents are registered. The episode runner
(autolab.sim.runner.run_episode) and the parallel grid (autolab.analysis.grid)
look names up here, in every worker process, so no script needs to patch anything.

    ei, mcts                      Keira's GP-EI baseline and MCTS (kwargs passed through)
    voi_rule                      Adarsh's one-step value-of-information rule
    pandora_stop                  cost-aware stopping from Pandora's Box (Xie et al. 2025), GP-EI picks
    kg, kg_voi, kg_stop           knowledge gradient (Frazier et al. 2009): KG picks; never stops /
                                  one-step VOI stops / stops when lam * KG <= cost (lam=...)
    gate*                         Adarsh's learned stopping gate (theta=..., e.g. gate_hard_voi)
    llm, llm_mock                 Adarsh's LLM agent (needs the anthropic/pydantic extras)
    fs*, ss*, ds*, gs*            ch. 22 online planners (ONLINE_PLANNERS below; kwargs
                                  override the preset, e.g. make_policy("ss2", n_samples=100))
    pomdp_*                       ch. 21 offline solver policies (path=<solved .pkl>)
    learned_*                     offline-RL stopping rules (path=<model .json>)
    model_*                       offline-RL learned models + PBVI (kind=..., mode=...)
    <stop>_<picker>               ch. 15 exploration: stop in never/voi/mcts, picker in
                                  ei/greedy/quantile/ucb1/thompson/mcts (e.g. voi_thompson);
                                  kwargs: n_sims (MCTS stopping), alpha (quantile), c (UCB1)

Settings are never dropped silently: an override is applied, and an argument an agent
cannot use raises TypeError when the agent is built.
"""
from __future__ import annotations

ONLINE_PLANNERS = {
    "fs1": ("fs", {"depth": 1}), "fs2": ("fs", {"depth": 2}), "fs3": ("fs", {"depth": 3}),
    "fs2_ei": ("fs", {"depth": 2, "picker": "ei"}), "fs3_ei": ("fs", {"depth": 3, "picker": "ei"}),
    "ss2": ("ss", {"depth": 2, "n_samples": 10}), "ss3": ("ss", {"depth": 3, "n_samples": 5}),
    "ss2_ei": ("ss", {"depth": 2, "n_samples": 10, "picker": "ei"}),
    "ss3_ei": ("ss", {"depth": 3, "n_samples": 5, "picker": "ei"}),
    "ss2_m3": ("ss", {"depth": 2, "n_samples": 3}),
    "ds2": ("ds", {"depth": 2}), "ds3": ("ds", {"depth": 3}),
    "ds2_ei": ("ds", {"depth": 2, "picker": "ei"}), "ds3_ei": ("ds", {"depth": 3, "picker": "ei"}),
    "ds3_p100": ("ds", {"depth": 3, "n_particles": 100, "min_particles": 8}),
    "gs3": ("gs", {"depth": 3, "k_max": 30}), "gs3_ei": ("gs", {"depth": 3, "k_max": 30, "picker": "ei"}),
    "gs6": ("gs", {"depth": 6, "k_max": 60}),
}


PICKER_SETTINGS = {"n_sims", "alpha", "c"}


def _online(kind):
    if kind == "fs":
        from autolab.agents.online.forward_search import ForwardSearchPolicy as P
    elif kind == "ss":
        from autolab.agents.online.sparse_sampling import SparseSamplingPolicy as P
    elif kind == "ds":
        from autolab.agents.online.despot import DespotPolicy as P
    else:
        from autolab.agents.online.gap_search import GapSearchPolicy as P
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
    if name in ("llm", "llm_mock"):
        from autolab.agents.llm import LLMPolicy
        return LLMPolicy(**kw)
    if name in ONLINE_PLANNERS:
        kind, base = ONLINE_PLANNERS[name]
        return _online(kind)(**{**base, **kw})          # unknown keys raise TypeError in the constructor
    if name.startswith("pomdp_"):
        from autolab.agents.offline_solvers.policy import OfflinePOMDPPolicy
        return OfflinePOMDPPolicy(**kw)
    if name.startswith("learned_"):
        from autolab.agents.offline_rl.deploy import LearnedStopPolicy
        return LearnedStopPolicy(**kw)
    if name.startswith("model_"):
        from autolab.agents.offline_rl.model_based import LearnedModelPolicy
        return LearnedModelPolicy(**kw)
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
