"""The raw learned gate: a learned stopping gate that sees only the GP belief (a top-10 belief
summary), with no utility-derived inputs.

The learned gate in gate.py reads hand-designed features computed from the task's payoff
model (value of stopping, chance of meeting spec, expected excess over the threshold, and the
one-step VOI ratio itself). This gate gets none of those. It reads, for the top N_TOP
candidates by upper confidence bound (mu + 2 sd), sorted:

    mu_k - tau     predicted score relative to the spec threshold (tau is part of the task)
    sd_k           posterior standard deviation
    tested_k       1 if already measured

plus three global inputs: a bias, the fraction of the budget left, and the reading-noise sd.
That is 3 * N_TOP + 3 = 33 numbers. It never sees the payoff, the commit cost or the
experiment cost, so it must learn from reward alone when stopping pays.

Policy: a one-hidden-layer MLP (tanh, N_HIDDEN units) giving P(continue | belief). GP-EI picks
the experiment when it continues, as for every other stopping rule; on stop, the shared
terminal rule commits or abandons.

Training (experiments/raw_gate.py): likelihood-ratio policy gradient with reward-to-go and
baseline subtraction (ADM 11.3-11.5), Adam steps, on the same synthetic GP labs as the
learned gate (autolab.sim.synthetic, hard pools). The baseline is the value of stopping now,
as in gate.py. A baseline only lowers the gradient's variance during training; the policy
never sees it.
"""
from __future__ import annotations

import numpy as np

from autolab.agents.baselines import EIPolicy, Policy, terminal_action
from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig
from autolab.sim.synthetic import synthetic_pool
from autolab.sim.utility import stop_value

N_TOP = 10
N_IN = 3 * N_TOP + 3
N_HIDDEN = 16


def features(state: AgentState) -> np.ndarray:
    """The raw-belief inputs (length N_IN). Pools smaller than N_TOP are padded with zeros."""
    m, b = state.model, state.belief
    mu, sd = b.mu, np.sqrt(np.maximum(b.var, 0.0))
    top = np.argsort(-(mu + 2.0 * sd))[:N_TOP]
    per = np.zeros((N_TOP, 3))
    per[:len(top), 0] = mu[top] - m.tau
    per[:len(top), 1] = sd[top]
    per[:len(top), 2] = state.tested[top]
    return np.r_[1.0, state.remaining / m.budget, np.sqrt(m.noise_var), per.ravel()]


# ------------------------------------------------------------------- the MLP --
def init_params(rng: np.random.Generator) -> dict:
    """Small random weights; output bias +2 so the untrained gate almost always continues."""
    return dict(W1=rng.normal(0, 1 / np.sqrt(N_IN), (N_HIDDEN, N_IN)), b1=np.zeros(N_HIDDEN),
                w2=rng.normal(0, 0.1 / np.sqrt(N_HIDDEN), N_HIDDEN), b2=np.array(2.0))


def logit(params: dict, x: np.ndarray) -> tuple[float, np.ndarray]:
    h = np.tanh(params["W1"] @ x + params["b1"])
    return float(params["w2"] @ h + params["b2"]), h


def p_continue(params: dict, x: np.ndarray) -> float:
    z, _ = logit(params, x)
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))


def grad_logit(params: dict, x: np.ndarray) -> dict:
    """d logit / d params, by backpropagation."""
    _, h = logit(params, x)
    dh = params["w2"] * (1 - h * h)
    return dict(W1=np.outer(dh, x), b1=dh, w2=h, b2=np.array(1.0))


def to_lists(params: dict) -> dict:
    return {k: np.asarray(v).tolist() for k, v in params.items()}


def from_lists(d: dict) -> dict:
    return {k: np.asarray(d[k], float) for k in ("W1", "b1", "w2", "b2")}


class RawGatePolicy(Policy):
    """GP-EI picks; the raw-belief MLP gate decides whether to run the experiment."""
    name = "raw_gate"

    def __init__(self, params: dict, greedy: bool = True):
        self.params = from_lists(params) if isinstance(params["W1"], list) else params
        self.greedy = greedy
        self._ei = EIPolicy()

    def reset(self, rng):
        super().reset(rng)
        self._ei.reset(rng)

    def act(self, state):
        if not state.measurable().any():
            return terminal_action(state)
        p = p_continue(self.params, features(state))
        go = p > 0.5 if self.greedy else self.rng.random() < p
        return self._ei.act(state) if go else terminal_action(state)


# ------------------------------------------------------------- training data --
def rollout(args) -> dict:
    """One training campaign on a fresh synthetic pool with the stochastic gate.

    Same structure as gate.rollout: per-decision inputs, actions (1 = continue), reward-to-go,
    baseline (value of stopping now), and the campaign's net utility."""
    params, seed, hard = args
    params = from_lists(params)
    cfg = TaskConfig()
    pool = synthetic_pool(np.random.default_rng([seed, 0]), hard)
    task = LabTask(pool, cfg)
    env_rng = np.random.default_rng([seed, 1])
    pol_rng = np.random.default_rng([seed, 3])
    state = AgentState(pool.X, AgentModel.from_task(task), np.random.default_rng([seed, 4]))
    ei = EIPolicy()
    for k in np.random.default_rng([seed, 2]).choice(pool.K, size=cfg.n_init, replace=False):
        state.observe(int(k), *task.measure(int(k), env_rng))

    xs, acts, base = [], [], []
    while state.measurable().any():
        x = features(state)
        go = pol_rng.random() < p_continue(params, x)
        xs.append(x)
        acts.append(int(go))
        base.append(stop_value(state.belief.mu, state.belief.var, state.model)[0])
        if not go:
            break
        k = ei.act(state)[1]
        state.observe(k, *task.measure(k, env_rng))

    action = terminal_action(state)
    final = task.commit_reward(action[1]) if action[0] == "commit" else 0.0
    n_cont = int(sum(acts))
    rtg = np.array([final - cfg.cost * (n_cont - sum(acts[:t])) for t in range(len(acts))])
    return dict(x=np.array(xs).reshape(-1, N_IN), a=np.array(acts), rtg=rtg, base=np.array(base),
                ret=final - state.spent, n=state.n_attempts)


def gradient(params: dict, batch) -> dict:
    """Likelihood-ratio policy gradient with reward-to-go and baseline subtraction, averaged
    over a batch of rollout() campaigns. For a Bernoulli policy with logit z,
    grad log pi(a | s) = (a - p) * grad z."""
    g = {k: np.zeros_like(v) for k, v in params.items()}
    for ep in batch:
        for x, a, rtg, b in zip(ep["x"], ep["a"], ep["rtg"], ep["base"]):
            w = (a - p_continue(params, x)) * (rtg - b)
            for k, v in grad_logit(params, x).items():
                g[k] += w * v
    return {k: v / len(batch) for k, v in g.items()}
