"""A learned stopping gate on top of the GP-EI baseline.

The agent makes one learned decision per step: run another experiment, or stop.

    continue -> the baseline's expected-improvement rule picks the experiment
    stop     -> the shared terminal rule (commit to the best candidate, or abandon)

The gate is a logistic policy over a few summary features of the belief:

    P(continue | s) = sigmoid(theta . phi(s))

It is trained by policy gradient (likelihood ratio with reward-to-go and
baseline subtraction; Algorithms for Decision Making, ch. 11) on SYNTHETIC
pools sampled from a GP prior, never on the three real datasets, so the real
pools are a held-out test.

There is no tree search and no lookahead anywhere in this agent.
"""
from __future__ import annotations

import numpy as np

from autolab.agents.baselines import EIPolicy, Policy, terminal_action
from autolab.agents.mcts import target_ei
from autolab.agents.voi import voi_ratio
from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig
from autolab.sim.synthetic import synthetic_pool
from autolab.sim.utility import expected_commit_value

FEATURES = [
    "bias",
    "stop_value",          # value of stopping now: max(0, best expected commit value)
    "p_best",              # chance the best commit candidate meets spec
    "sd_best",             # posterior sd of that candidate
    "p_untested_max",      # best chance of meeting spec among untested candidates
    "target_ei_max",       # largest E[(f - tau)+] among untested candidates
    "budget_left",         # fraction of the budget remaining
    "voi_ratio",           # value of one more experiment / its cost (optional 8th input)
]
N_BASE = 7                 # gates trained with 7 weights do not use voi_ratio

def features(state: AgentState, n: int = N_BASE) -> np.ndarray:
    """The gate's inputs. n = 7 gives the base inputs; n = 8 adds voi_ratio."""
    m, b = state.model, state.belief
    mu, var = b.mu, b.var
    sd = np.sqrt(var)
    eu = expected_commit_value(mu, var, m)
    kb = int(np.argmax(eu))
    p = (eu + m.commit_cost) / m.payoff
    un = state.measurable()
    return np.array([
        1.0,
        max(0.0, float(eu[kb])),
        float(p[kb]),
        float(sd[kb]),
        float(p[un].max()) if un.any() else 0.0,
        float(target_ei(mu[un], sd[un], m.tau).max()) if un.any() else 0.0,
        state.remaining / m.budget,
    ] + ([voi_ratio(state)] if n > N_BASE else []))


def p_continue(theta: np.ndarray, phi: np.ndarray) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(theta @ phi, -30, 30))))


class GatePolicy(Policy):
    """EI picks the experiment; the learned gate decides whether to run it."""
    name = "gate"

    def __init__(self, theta, greedy: bool = True):
        self.theta = np.asarray(theta, float)
        self.greedy = greedy
        self._ei = EIPolicy()

    def act(self, state):
        if not state.measurable().any():
            return terminal_action(state)
        p = p_continue(self.theta, features(state, len(self.theta)))
        go = p > 0.5 if self.greedy else self.rng.random() < p
        return self._ei.act(state) if go else terminal_action(state)


def rollout(args) -> dict:
    """One training campaign on a fresh synthetic pool with the stochastic gate.

    Returns per-decision features, actions (1 = continue), reward-to-go and the
    baseline value, plus the campaign's net utility.
    """
    theta, seed, hard = args
    theta = np.asarray(theta, float)
    cfg = TaskConfig()
    pool = synthetic_pool(np.random.default_rng([seed, 0]), hard)
    task = LabTask(pool, cfg)
    env_rng = np.random.default_rng([seed, 1])
    pol_rng = np.random.default_rng([seed, 3])
    state = AgentState(pool.X, AgentModel.from_task(task), np.random.default_rng([seed, 4]))
    ei = EIPolicy()

    for k in np.random.default_rng([seed, 2]).choice(pool.K, size=cfg.n_init, replace=False):
        state.observe(int(k), *task.measure(int(k), env_rng))

    phis, acts, base = [], [], []
    while state.measurable().any():
        phi = features(state, len(theta))
        go = pol_rng.random() < p_continue(theta, phi)
        phis.append(phi)
        acts.append(int(go))
        base.append(phi[1])                       # baseline b(s) = value of stopping now
        if not go:
            break
        k = ei.act(state)[1]
        state.observe(k, *task.measure(k, env_rng))

    action = terminal_action(state)
    final = task.commit_reward(action[1]) if action[0] == "commit" else 0.0
    n_cont = int(sum(acts))
    # reward-to-go of decision t: cost of every experiment from t on, plus the final payoff
    rtg = np.array([final - cfg.cost * (n_cont - sum(acts[:t])) for t in range(len(acts))])
    return dict(phi=np.array(phis).reshape(-1, len(theta)), a=np.array(acts), rtg=rtg,
                base=np.array(base), ret=final - state.spent, n=state.n_attempts)


# ---------------------------------------------------- policy-gradient training --
def gradient(theta, batch):
    """Likelihood-ratio policy gradient with reward-to-go and baseline subtraction (ADM 11.3-11.5),
    averaged over a batch of rollout() campaigns (originally experiments/gate_train.py)."""
    g = np.zeros_like(theta)
    for ep in batch:
        for phi, a, rtg, b in zip(ep["phi"], ep["a"], ep["rtg"], ep["base"]):
            p = p_continue(theta, phi)
            g += (a - p) * phi * (rtg - b)       # grad log pi = (a - p) phi for a logistic policy
    return g / len(batch)
