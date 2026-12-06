"""An agent state that ESTIMATES the observation model from its own readings.

Normally the agent is handed the simulator's noise level, failure rate and outlier rate
(AgentModel.from_task). A real lab does not know these. EstimatingState starts from a
prior guess (the assumed TaskConfig, by default the project defaults) and updates it as
the campaign runs, the way a deployed system would:

    fail_prob     Beta posterior mean from the failures seen so far
                  (prior: the guessed rate, worth FAIL_PRIOR_N pretend experiments)
    outlier_prob  Beta posterior mean from the readings the outlier check rejected
                  (prior: the guessed rate, worth OUTLIER_PRIOR_N pretend readings)
    noise_var     fitted with the GP hyperparameters by maximum a posteriori, at every
                  refit (every 5 readings): log-normal prior centred on the guess, log-sd
                  NOISE_PRIOR_SD (a factor of ~2.7 either way at one sd)

Everything the economics depend on (cost, payoff, target, budget) stays given: the lab
sets those. outlier_var stays at the guess: too rare to estimate from ~15 readings.
The planners are unchanged; they read state.model at every decision, so they plan with
the current estimates ("certainty equivalence").
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from .gp import GaussianBelief, GPHyper, gaussian_kernel
from .pomdp import AgentState

FAIL_PRIOR_N = 10.0
OUTLIER_PRIOR_N = 20.0
NOISE_PRIOR_SD = 1.0


def fit_hyper_noise(X: np.ndarray, y: np.ndarray, noise0: float, rng: np.random.Generator,
                    prev: GPHyper | None = None, prev_noise: float | None = None,
                    n_restarts: int = 2) -> tuple[GPHyper, float]:
    """As gp.fit_hyper (same priors on lengthscales and signal variance), plus the noise variance."""
    n, d = X.shape
    eye = np.eye(n)
    log_ls0, log_n0 = np.log(0.5), np.log(noise0)

    def neg_log_post(theta):
        ls, sf2, nv = np.exp(theta[:d]), np.exp(theta[d]), np.exp(theta[d + 1])
        Kxx = gaussian_kernel(X, X, ls, sf2) + (nv + 1e-6) * eye
        try:
            L = np.linalg.cholesky(Kxx)
        except np.linalg.LinAlgError:
            return 1e10
        a = np.linalg.solve(L.T, np.linalg.solve(L, y))
        nll = 0.5 * y @ a + np.log(np.diag(L)).sum()
        prior = (0.5 * ((theta[:d] - log_ls0) ** 2).sum() + 0.5 * (theta[d] / 0.25) ** 2
                 + 0.5 * ((theta[d + 1] - log_n0) / NOISE_PRIOR_SD) ** 2)
        return nll + prior

    bounds = ([(np.log(0.03), np.log(5.0))] * d + [(np.log(0.05), np.log(10.0))]
              + [(np.log(1e-4), np.log(16.0))])
    starts = [np.r_[np.full(d, log_ls0), 0.0, log_n0]]
    if prev is not None:
        starts.append(np.r_[np.log(prev.ls), np.log(prev.sf2), np.log(prev_noise or noise0)])
    else:
        for _ in range(n_restarts):
            starts.append(np.r_[rng.uniform(np.log(0.1), np.log(2.0), d), rng.uniform(-1, 1), log_n0])
    best = min((minimize(neg_log_post, s0, method="L-BFGS-B", bounds=bounds) for s0 in starts),
               key=lambda r: r.fun)
    return GPHyper(ls=np.exp(best.x[:d]), sf2=float(np.exp(best.x[d]))), float(np.exp(best.x[d + 1]))


class EstimatingState(AgentState):
    """AgentState whose model's noise, failure and outlier rates are estimated online."""

    def __init__(self, X, model, rng):
        super().__init__(X, model, rng)
        self.prior_model = model
        self.noise_trace: list[float] = []

    def observe(self, k, failed, y):
        super().observe(k, failed, y)
        p, n_bad = self.prior_model, sum(1 for g in self.good if not g)
        fail = (self.n_fail + FAIL_PRIOR_N * p.fail_prob) / (self.n_attempts + FAIL_PRIOR_N)
        out = (n_bad + OUTLIER_PRIOR_N * p.outlier_prob) / (len(self.good) + OUTLIER_PRIOR_N)
        self.model = replace(self.model, fail_prob=float(fail), outlier_prob=float(out))

    def refit(self):
        """As AgentState.refit, but the noise variance is fitted too, then all readings replayed."""
        m = self.model
        self._since_refit = 0
        good = self.good + [True] * (len(self.obs) - len(self.good))
        ks = np.array([k for (k, _), g in zip(self.obs, good) if g], int)
        ys = np.array([y for (_, y), g in zip(self.obs, good) if g])
        if len(ks) >= m.min_fit_points:
            first = not self.noise_trace
            self.hyper, nv = fit_hyper_noise(self.X[ks], ys, self.prior_model.noise_var, self.rng,
                                             prev=None if first else self.hyper,
                                             prev_noise=None if first else m.noise_var)
            self.model = replace(m, noise_var=nv)
            self.noise_trace.append(nv)
        self.belief = GaussianBelief.prior(self.X, self.hyper)
        self.good = []
        for k, y in self.obs:
            self._absorb(k, y)
