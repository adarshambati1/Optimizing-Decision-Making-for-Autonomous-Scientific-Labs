"""Adarsh's one-step value-of-information rule (originally autolab/agents/gate.py).

    VOI(k) = (1 - fail_prob) * ( E_y[ V_stop(belief after y) ] - V_stop(belief now) )

The rule keeps running GP-EI's pick while some experiment's one-step value of
information exceeds its cost, then takes the shared terminal action.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from autolab.agents.baselines import EIPolicy, Policy, terminal_action
from autolab.sim.pomdp import AgentState
from autolab.sim.utility import expected_commit_value

_Z, _W = np.polynomial.hermite_e.hermegauss(15)
_W = _W / np.sqrt(2 * np.pi)

def voi_ratio(state: AgentState, n_top: int = 8, cap: float = 5.0) -> float:
    """One-step value of information, in units of the experiment cost.

    For each of the top untested candidates (by upper confidence bound), compute
    how much the value of stopping is expected to rise after one reading on it:

        VOI(k) = (1 - fail_prob) * ( E_y[ V_stop(belief after y) ] - V_stop(belief now) )

    The belief update is exact for a Gaussian belief (the posterior variance does
    not depend on y; the posterior mean shifts linearly in y), and the expectation
    over y is done by Gauss-Hermite quadrature. Outliers are ignored. Returns
    max_k VOI(k) / cost, capped. A ratio above 1 means some experiment is expected
    to pay for itself in one step; this is myopic, so it understates the value of
    experiments that only pay off in combination.
    """
    m, b = state.model, state.belief
    un = np.flatnonzero(state.measurable())
    if len(un) == 0:
        return 0.0
    mu, Sigma, var = b.mu, b.Sigma, b.var
    v0 = max(0.0, float(expected_commit_value(mu, var, m).max()))
    cand = un[np.argsort(-(mu[un] + 2.0 * np.sqrt(var[un])))[:n_top]]
    best = 0.0
    for k in cand:
        s = Sigma[:, k]
        v = s[k] + m.noise_var
        sd1 = np.sqrt(np.maximum(var - s * s / v, 1e-12))
        M = mu[None, :] + _Z[:, None] * (s / np.sqrt(v))[None, :]
        eu = m.payoff * ndtr((M - m.tau) / sd1[None, :]) - m.commit_cost
        vz = np.maximum(0.0, eu.max(axis=1))
        best = max(best, (1 - m.fail_prob) * float(_W @ vz - v0))
    return float(min(cap, max(0.0, best) / max(m.cost, 1e-12)))


class VOIRulePolicy(Policy):
    """No learning: run EI's pick while some experiment's one-step value of
    information exceeds its cost, then stop. A cost-aware stopping rule."""
    name = "voi_rule"

    def __init__(self):
        self._ei = EIPolicy()

    def act(self, state):
        if not state.measurable().any() or voi_ratio(state) <= 1.0:
            return terminal_action(state)
        return self._ei.act(state)


# ------------------------------------------------------------- training data --
