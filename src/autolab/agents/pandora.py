"""Cost-aware stopping from Pandora's Box (Xie, Cai, Terenin, Frazier & Scully 2025,
"Cost-aware Stopping for Bayesian Optimization", arXiv 2507.12453; Xie et al., NeurIPS 2024).

Their rule: stop when the largest expected improvement of any candidate is at most the
cost of evaluating it. It is Bayesian-optimal in Pandora's Box (independent candidates,
an evaluation reveals the value exactly), and it equals the Pandora's Box Gittins-index
stopping rule.

Translated to this task, the "value" of candidate k is its commit utility
U_k = V * 1[f_k >= tau] - C_commit, and stopping now is worth v0 = max(0, max_j E_b[U_j]).
U_k takes only two values, so its expected improvement over v0 has a closed form:

    EI_k = E_b[(U_k - v0)^+] = P_b(f_k >= tau) * (V - C_commit - v0)^+

The agent picks experiments with GP-EI (as the one-step rule does, so only the stopping
rule differs) and stops when max_k EI_k <= cost. Unlike the one-step VOI rule it treats
one experiment as revealing a candidate's value exactly (no reading noise) and ignores
what that reading says about other candidates (no GP correlation), as Pandora's Box does.
With equal costs, EI per unit cost picks the same candidate as EI, so the acquisition
matches the paper's LogEIPC pairing up to the EI incumbent.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from autolab.agents.baselines import EIPolicy, Policy, terminal_action
from autolab.sim.utility import stop_value


def pandora_ei(state) -> float:
    """max over measurable candidates of E[(U_k - v0)^+], in payoff units."""
    m, b = state.model, state.belief
    cand = np.flatnonzero(state.measurable())
    if len(cand) == 0:
        return 0.0
    v0, _ = stop_value(b.mu, b.var, m)
    p = ndtr((b.mu[cand] - m.tau) / np.sqrt(np.maximum(b.var[cand], 1e-12)))
    return float(p.max() * max(0.0, m.payoff - m.commit_cost - v0))


class PandoraStopPolicy(Policy):
    """GP-EI picks; stop when no candidate's expected improvement in commit utility beats its cost."""
    name = "pandora_stop"

    def __init__(self):
        self._ei = EIPolicy()

    def reset(self, rng):
        self._ei.reset(rng)

    def act(self, state):
        if not state.measurable().any() or pandora_ei(state) <= state.model.cost:
            return terminal_action(state)
        return self._ei.act(state)
