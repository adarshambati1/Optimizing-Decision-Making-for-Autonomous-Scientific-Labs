"""Branch and bound on the GP belief (ADM ch. 22): forward search that skips provably useless branches.

It returns exactly the forward-search value and action at the same depth, using two bounds:

    lower  U_lo(b) = V_stop(b)                         stopping now is always available
    upper  U_hi(b) = (V - C_commit)^+ * min(1, sum_k P_b(f_k >= tau))

U_hi is the value of learning every working-set score for free: you would commit exactly
when some candidate meets the target, so the value is (V - C_commit) * P(some f_k >= tau),
and the union bound caps that probability. It bounds every search value below b:
  * at a leaf, max(0, max_k V P_k - C_commit) <= (V - C_commit) * max_k P_k <= U_hi;
  * one reading cannot raise it in expectation: E_y[P_b'(f_k >= tau)] = P_b(f_k >= tau)
    (the posterior probability is a martingale), and min(1, .) is concave.
So Q(b, measure k) <= -cost + U_hi(b) for every k. Pruning rules, at every node:
  * if V_stop(b) >= -cost + U_hi(b), no experiment can beat stopping: stop without expanding;
  * once some action reaches -cost + U_hi(b), the remaining actions cannot beat it: skip them.
Actions are tried in the forward search's order (highest upper confidence bound first), so
the first action that reaches the bound is the one forward search would also pick.

The expectation over y uses Gauss-Hermite quadrature, under which the martingale identity
holds only approximately; a slack of SLACK payoff units keeps the pruning conservative.
tests/test_branch_and_bound.py checks the actions match forward search exactly.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from autolab.agents.baselines import terminal_action
from autolab.agents.online.forward_search import ForwardSearch, ForwardSearchPolicy

SLACK = 1e-6


class BranchAndBound(ForwardSearch):
    """ForwardSearch with the lower/upper-bound pruning above. Counts pruned branches."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pruned = 0

    def upper(self, mu, var) -> float:
        m = self.m
        p = ndtr((mu - m.tau) / np.sqrt(np.maximum(var, 1e-12)))
        return max(0.0, m.payoff - m.commit_cost) * min(1.0, float(p.sum()))

    def value(self, mu, Sigma, avail, d):
        """U_d(b), equal to ForwardSearch.value but with pruning."""
        self.nodes += 1
        var = np.diag(Sigma)
        best = self.stop_value(mu, var)
        if d == 0:
            return best
        cap = -self.m.cost + self.upper(mu, var)              # no measure action can exceed this
        acts = self.actions(mu, Sigma, avail)
        for i, k in enumerate(acts):
            if best >= cap - SLACK:
                self.pruned += len(acts) - i
                break
            best = max(best, self.q(mu, Sigma, avail, int(k), d))
        return best


class BranchAndBoundPolicy(ForwardSearchPolicy):
    """Plan with branch and bound at every real decision; same interface as ForwardSearchPolicy."""
    name = "branch_and_bound"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pruned = 0

    def act(self, state):
        meas = state.measurable()
        if not meas.any():
            return terminal_action(state)
        m, b = state.model, state.belief
        n_left = int(np.floor(state.remaining / m.cost + 1e-9))
        d = min(self.depth, n_left)
        S = self.working_set(state)
        mu, Sigma = b.mu[S].copy(), b.Sigma[np.ix_(S, S)].copy()
        avail = meas[S]
        bb = BranchAndBound(m, self.n_actions, n_quad_inner=self.n_quad_inner)
        var = np.diag(Sigma)
        v_stop = bb.stop_value(mu, var)
        cap = -m.cost + bb.upper(mu, var)
        best_k, best_q = None, v_stop
        acts = bb.actions(mu, Sigma, avail)
        for i, k in enumerate(acts):
            if best_q >= cap - SLACK:                          # nothing left can beat the best so far
                bb.pruned += len(acts) - i
                break
            qk = bb.q(mu, Sigma, avail, int(k), d)
            if qk > best_q + 1e-12:
                best_k, best_q = int(k), qk
        self.nodes += bb.nodes
        self.pruned += bb.pruned
        if best_k is None:
            return terminal_action(state)
        return ("measure", int(S[best_k])) if self.picker == "self" else self._ei.act(state)
