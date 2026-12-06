"""The estimated-model arm is fair: no agent sees the true world, every agent gets the same
estimator, and the default path (AgentState) is unchanged.

    python tests/test_estimate.py
"""
from __future__ import annotations

import numpy as np

from autolab.agents.baselines import Policy, terminal_action
from autolab.sim import estimate
from autolab.sim.datasets import load_pool
from autolab.sim.estimate import EstimatingState
from autolab.sim.pomdp import AgentModel, LabTask, TaskConfig
from autolab.sim.runner import run_episode

POOL = load_pool("p3ht")
WORLD = TaskConfig(noise_scale=4.0, fail_prob=0.3, outlier_prob=0.2)    # far from the defaults


class Spy(Policy):
    """Records the model the agent is shown at every decision; measures 12 times, then stops."""
    name = "spy"

    def __init__(self):
        self.seen = []

    def act(self, state):
        self.seen.append(state.model)
        if state.n_attempts >= 12 or not state.measurable().any():
            return terminal_action(state)
        return ("measure", int(np.flatnonzero(state.measurable())[0]))


def test_starts_from_the_prior_not_the_world():
    spy = Spy()
    run_episode(POOL, WORLD, spy, 0, assumed_cfg=TaskConfig(), state_cls=EstimatingState)
    first, prior = spy.seen[0], AgentModel.from_task(LabTask(POOL, TaskConfig()))
    truth = AgentModel.from_task(LabTask(POOL, WORLD))
    # before the first refit the agent holds the default guess for noise, never the true value
    assert first.noise_var == prior.noise_var != truth.noise_var
    assert first.outlier_var == prior.outlier_var
    # the economics are the lab's own numbers and stay exactly as given
    for f in ("cost", "budget", "payoff", "commit_cost", "tau"):
        assert getattr(spy.seen[-1], f) == getattr(prior, f)


def test_rates_come_only_from_the_agents_own_readings():
    spy = Spy()
    run_episode(POOL, WORLD, spy, 1, assumed_cfg=TaskConfig(), state_cls=EstimatingState)
    # replay: the failure estimate after the run is the Beta posterior mean of the failures it saw
    st = EstimatingState(POOL.X, AgentModel.from_task(LabTask(POOL, TaskConfig())), np.random.default_rng(0))
    task, rng = LabTask(POOL, WORLD), np.random.default_rng([1, 1])
    for k in np.random.default_rng([1, 2]).choice(POOL.K, size=WORLD.n_init, replace=False):
        st.observe(int(k), *task.measure(int(k), rng))
    n, q = st.n_attempts, st.n_fail
    assert np.isclose(st.model.fail_prob, (q + estimate.FAIL_PRIOR_N * TaskConfig().fail_prob) / (n + estimate.FAIL_PRIOR_N))


def test_same_estimator_for_every_agent():
    """Two different agents, same seed: identical model whenever they have seen identical readings."""
    a, b = Spy(), Spy()
    run_episode(POOL, WORLD, a, 2, assumed_cfg=TaskConfig(), state_cls=EstimatingState)
    run_episode(POOL, WORLD, b, 2, assumed_cfg=TaskConfig(), state_cls=EstimatingState)
    assert a.seen == b.seen


def test_default_path_unchanged():
    """state_cls defaults to AgentState: results equal a run that never mentions it."""
    r1 = run_episode(POOL, TaskConfig(), "voi_rule", 3)
    from autolab.sim.pomdp import AgentState
    r2 = run_episode(POOL, TaskConfig(), "voi_rule", 3, state_cls=AgentState)
    assert r1["net_utility"] == r2["net_utility"] and r1["n_measure"] == r2["n_measure"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
