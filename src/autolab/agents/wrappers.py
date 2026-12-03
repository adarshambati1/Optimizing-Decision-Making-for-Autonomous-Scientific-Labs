"""Agent wrappers used by the trade analysis (originally experiments/trade.py).

    FixedBudgetEI(n)          GP-EI that stops after n experiments beyond the initial design
    PlanningCost(base, lam)   a planner that plans as if each experiment cost lam times its real cost
"""
from __future__ import annotations

from dataclasses import replace

from autolab.agents.baselines import EIPolicy, Policy, terminal_action


class FixedBudgetEI(Policy):
    """GP-EI that stops after n experiments (beyond the initial design)."""

    def __init__(self, n):
        self.n, self._ei = n, EIPolicy()

    def reset(self, rng):
        super().reset(rng)
        self.done = 0

    def act(self, state):
        if self.done >= self.n or not state.measurable().any():
            return terminal_action(state)
        self.done += 1
        return self._ei.act(state)


class PlanningCost(Policy):
    """Wrap a planner so it plans as if each experiment cost lam times its real cost."""

    def __init__(self, base, lam):
        self.base, self.lam = base, lam

    def reset(self, rng):
        super().reset(rng)
        self.base.reset(rng)

    def act(self, state):
        if self.lam == 1.0:
            return self.base.act(state)
        m = state.model
        real = m
        # cost x lam, and a budget with the same number of affordable experiments left
        state.model = replace(m, cost=m.cost * self.lam, budget=state.spent + self.lam * (m.budget - state.spent))
        try:
            return self.base.act(state)
        finally:
            state.model = real
