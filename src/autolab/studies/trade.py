"""Trade analysis (ADM 14.4): one knob per agent family (originally experiments/trade.py).

    ei_B{n}     GP-EI with a fixed budget of n experiments after the 3 initial ones
    voi_L{x}    the one-step rule, planning as if each experiment cost x times its real cost
    fs2_L{x}    depth-2 forward search (GP-EI picks), same planning-cost multiplier
    mcts_L{x}   MCTS, same planning-cost multiplier
    gate_T{t}   Adarsh's gate, continue iff P(continue) > t (t = 0.5 as deployed)

Runner: experiments/trade.py. The Pareto filter is autolab.analysis.stats.pareto.
"""
from __future__ import annotations

import json

from autolab.agents.baselines import terminal_action
from autolab.agents.mcts import BeliefMCTS
from autolab.agents.wrappers import FixedBudgetEI, PlanningCost
from autolab.studies.robustness import GATE

LAMBDAS = [0.25, 0.5, 1.0, 2.0, 4.0]
FAMILIES = {
    "ei": [2, 5, 10, 20, 30, 47],
    "voi": LAMBDAS, "fs2": LAMBDAS, "mcts": LAMBDAS,
    "gate": [0.2, 0.35, 0.5, 0.65, 0.8],
}
KNOB = {"ei": "B", "voi": "L", "fs2": "L", "mcts": "L", "gate": "T"}


def policy_names(families=FAMILIES):
    return [f"{f}_{KNOB[f]}{v:g}" for f, vals in families.items() for v in vals]


def make(name):
    fam, knob = name.split("_", 1)
    v = float(knob[1:])
    if fam == "ei":
        return FixedBudgetEI(int(v))
    if fam == "gate":
        from autolab.agents.gate import GatePolicy, features, p_continue

        class Gate(GatePolicy):
            def act(self, state):
                if not state.measurable().any():
                    return terminal_action(state)
                go = p_continue(self.theta, features(state, len(self.theta))) > v
                return self._ei.act(state) if go else terminal_action(state)
        return Gate(json.load(open(GATE))["theta"])
    if fam == "voi":
        from autolab.agents.voi import VOIRulePolicy
        return PlanningCost(VOIRulePolicy(), v)
    if fam == "fs2":
        from autolab.agents.online.forward_search import ForwardSearchPolicy
        return PlanningCost(ForwardSearchPolicy(depth=2, picker="ei"), v)
    if fam == "mcts":
        return PlanningCost(BeliefMCTS(n_sims=200), v)
    raise ValueError(name)
