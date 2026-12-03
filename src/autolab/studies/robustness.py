"""Robustness study (ADM 14.3): conditions and agents (originally experiments/robustness.py).

Each condition is (changes to the TRUE world, changes to what the agent ASSUMES);
run with autolab.sim.runner.run_episode(pool, TaskConfig(**true), policy, seed,
assumed_cfg=TaskConfig(**assumed)). Runner: experiments/robustness.py.
"""
from __future__ import annotations

import json

import numpy as np

from autolab.agents.baselines import EIPolicy
from autolab.agents.mcts import BeliefMCTS
from autolab.paths import reference

GATE = str(reference("gate", "gate_weights_hard_voi.json"))
BC_MCTS = str(reference("offline_rl", "models/bc_mcts.json"))

# condition -> (changes to the TRUE world, changes to what the agent ASSUMES)
CONDITIONS = {
    "default": ({}, {}),
    "noise_x0.5": ({"noise_scale": 0.5}, {}), "noise_x2": ({"noise_scale": 2.0}, {}),
    "noise_x4": ({"noise_scale": 4.0}, {}),
    "known_noise_x0.5": ({"noise_scale": 0.5}, {"noise_scale": 0.5}),
    "known_noise_x2": ({"noise_scale": 2.0}, {"noise_scale": 2.0}),
    "known_noise_x4": ({"noise_scale": 4.0}, {"noise_scale": 4.0}),
    "outlier_0": ({"outlier_prob": 0.0}, {}), "outlier_0.2": ({"outlier_prob": 0.2}, {}),
    "fail_0": ({"fail_prob": 0.0}, {}), "fail_0.3": ({"fail_prob": 0.3}, {}),
    "init_1": ({"n_init": 1}, {"n_init": 1}), "init_10": ({"n_init": 10}, {"n_init": 10}),
}
AGENTS = ["ei", "mcts", "voi_rule", "gate", "fs2_ei", "ds3_ei", "bc_mcts"]


def make_agent(name):
    if name == "ei":
        return EIPolicy()
    if name == "mcts":
        return BeliefMCTS(n_sims=200)
    if name == "voi_rule":
        from autolab.agents.voi import VOIRulePolicy
        return VOIRulePolicy()
    if name == "gate":
        from autolab.agents.gate import GatePolicy
        return GatePolicy(theta=json.load(open(GATE))["theta"])
    if name == "fs2_ei":
        from autolab.agents.online.forward_search import ForwardSearchPolicy
        return ForwardSearchPolicy(depth=2, picker="ei")
    if name == "ds3_ei":
        from autolab.agents.online.despot import DespotPolicy
        return DespotPolicy(depth=3, picker="ei")
    if name == "bc_mcts":
        from autolab.agents.offline_rl.deploy import LearnedStopPolicy
        return LearnedStopPolicy(path=BC_MCTS)
    raise ValueError(name)


def paired(df, agent, cond, base="default"):
    """Per dataset: mean change in net utility from `base` to `cond` for one agent, paired by seed."""
    out = {}
    for ds, g in df[df.agent == agent].groupby("dataset"):
        piv = g.pivot_table(index="seed", columns="condition", values="net_utility")
        if cond in piv and base in piv:
            d = piv[cond] - piv[base]
            out[ds] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    return out


KEEP = ("net_utility", "spend", "n_measure", "committed", "hit_target", "wall_time")


def run_mismatched(pool, true_cfg, assumed_cfg, policy, seed: int) -> dict:
    """One campaign with the agent assuming `assumed_cfg` while the world follows `true_cfg`;
    returns the six fields the robustness, trade and tuning studies record."""
    from autolab.sim.runner import run_episode
    r = run_episode(pool, true_cfg, policy, seed, assumed_cfg=assumed_cfg)
    return {k: r[k] for k in KEEP}
