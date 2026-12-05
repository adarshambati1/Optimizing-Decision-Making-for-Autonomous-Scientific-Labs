"""Regret-bound stopping (UCB-LCB), after Makarova et al., "Automatic Termination for
Hyperparameter Optimization" (ICLR 2022).

The rule bounds how far the best tested candidate can be from the true best, then stops once
that bound is small:

    r_t = max_k UCB_k  -  max_{k tested} LCB_k,    UCB/LCB = mu -/+ beta * sd

r_t is a high-probability upper bound on the simple regret of the incumbent (the tested
candidate with the best lower bound). Stop when r_t <= eps.

Makarova et al. set eps to the size of the evaluation noise (there, the standard deviation of
the cross-validation estimate): once the remaining regret is below what one reading can
resolve, more experiments are not worth running. Here eps = c * reading-noise sd, and c is the
setting (c = 1 is their default). The rule ignores the experiment cost and the commit/abandon
payoff: it answers "is the optimum found to tolerance?", not "is another experiment worth
its cost?".

GP-EI picks experiments (as voi_rule and pandora_stop do), so only the stopping rule differs.
beta = 2 (roughly a 95% band per candidate); the paper's GP-UCB schedule grows with t and only
makes the rule stop later.
"""
from __future__ import annotations

import numpy as np

from autolab.agents.baselines import EIPolicy, Policy, terminal_action

BETA = 2.0


def regret_bound(state, beta: float = BETA) -> float:
    """max_k UCB_k - max_{tested k} LCB_k, in objective units (inf before anything is tested)."""
    b = state.belief
    if not state.tested.any():
        return np.inf
    sd = np.sqrt(np.maximum(b.var, 0.0))
    ucb = (b.mu + beta * sd).max()
    lcb = (b.mu - beta * sd)[state.tested].max()
    return float(ucb - lcb)


class UCBLCBStopPolicy(Policy):
    """GP-EI picks; stop when the UCB-LCB regret bound is at most c * reading-noise sd."""

    def __init__(self, c: float = 1.0, beta: float = BETA):
        self.c, self.beta = float(c), float(beta)
        self.name = f"ucb_lcb_{c:g}"
        self._ei = EIPolicy()

    def reset(self, rng):
        self._ei.reset(rng)

    def act(self, state):
        if not state.measurable().any():
            return terminal_action(state)
        eps = self.c * np.sqrt(state.model.noise_var)
        if regret_bound(state, self.beta) <= eps:
            return terminal_action(state)
        return self._ei.act(state)
