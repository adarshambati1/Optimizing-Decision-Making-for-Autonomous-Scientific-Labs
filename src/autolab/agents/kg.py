"""Knowledge gradient (Frazier, Powell & Dayanik 2009, correlated beliefs), the standard
one-step value-of-information method of Bayesian optimization.

    KG(k) = E_y[ max_j mu_j(after reading k) ] - max_j mu_j(now)

The reward behind it is "the best posterior mean at the end", in objective units. Three agents:

    kg           KG picks every experiment; spends the whole budget (like GP-EI)
    kg_voi       KG picks; our one-step VOI rule stops. Same stopping as voi_rule, so this
                 isolates the picker.
    kg_stop      KG picks and stops when (1 - fail_prob) * lam * max_k KG(k) <= cost: standard
                 cost-aware KG stopping. KG is in objective units, cost in payoff units, so it
                 needs an exchange rate lam (payoff per standard deviation of the objective).
                 The task does not supply one; experiments/kg.py tries several.

Our one-step VOI rule (agents/voi.py) is this same one-step computation with KG's reward
replaced by the task's: the payoff for committing to a candidate that meets the target,
minus the commit cost, or abandon for 0. kg_stop vs voi_rule therefore tests whether that
reward matters.

The expectation over y uses Gauss-Hermite quadrature (as voi.py does); outliers are ignored.
"""
from __future__ import annotations

import numpy as np

from autolab.agents.baselines import Policy, terminal_action
from autolab.agents.voi import voi_ratio

_Z, _W = np.polynomial.hermite_e.hermegauss(32)
_W = _W / np.sqrt(2 * np.pi)


def kg_values(state, cand: np.ndarray, chunk: int = 64) -> np.ndarray:
    """KG(k) for each k in cand, in objective (standardized) units."""
    m, b = state.model, state.belief
    mu, Sigma = b.mu, b.Sigma
    m0 = float(mu.max())
    out = np.empty(len(cand))
    for i in range(0, len(cand), chunk):
        ks = cand[i:i + chunk]
        S = Sigma[:, ks]                                        # (K, c)
        sig = S / np.sqrt(Sigma[ks, ks] + m.noise_var)          # sigma-tilde, (K, c)
        M = mu[None, :, None] + _Z[:, None, None] * sig[None]   # (Q, K, c)
        out[i:i + chunk] = _W @ M.max(axis=1) - m0
    return np.maximum(out, 0.0)


def kg_pick(state):
    cand = np.flatnonzero(state.measurable())
    return ("measure", int(cand[np.argmax(kg_values(state, cand))]))


class KGPolicy(Policy):
    """KG picks; never stops early (spends the whole budget, like GP-EI)."""
    name = "kg"

    def act(self, state):
        if not state.measurable().any():
            return terminal_action(state)
        return kg_pick(state)


class KGVOIPolicy(Policy):
    """KG picks; the one-step VOI rule (voi_rule's stopping) decides when to stop."""
    name = "kg_voi"

    def act(self, state):
        if not state.measurable().any() or voi_ratio(state) <= 1.0:
            return terminal_action(state)
        return kg_pick(state)


class KGStopPolicy(Policy):
    """Standard cost-aware KG: KG picks; stop when the best KG, priced at lam, is below the cost."""

    def __init__(self, lam: float = 1.0):
        self.lam = float(lam)
        self.name = f"kg_stop_{lam:g}"

    def act(self, state):
        cand = np.flatnonzero(state.measurable())
        if len(cand) == 0:
            return terminal_action(state)
        kg = kg_values(state, cand)
        m = state.model
        if (1 - m.fail_prob) * self.lam * kg.max() <= m.cost:
            return terminal_action(state)
        return ("measure", int(cand[np.argmax(kg)]))
