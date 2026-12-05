"""Run one episode (one lab campaign) and score it against ground truth.

Common random numbers: for a given seed, every policy sees the same random
initial design and the same stream of measurement noise / failures, so the
comparison between policies is paired.

    run_episode(pool, cfg, "mcts", seed, {"n_sims": 200})      # an agent by registry name
    run_episode(pool, cfg, my_policy, seed)                     # or a policy object
    run_episode(pool, true_cfg, policy, seed, assumed_cfg=cfg)  # the agent assumes a different world
    run_episode(pool, true_cfg, policy, seed, state_cls=EstimatingState)  # the agent estimates it

`assumed_cfg` (default: the world's own config) sets the model the agent plans
with, while `cfg` sets the simulated world. This is how the robustness study
(experiments/robustness.py) evaluates agents in worlds that differ from their model.
"""
from __future__ import annotations

import time

import numpy as np

from autolab.agents.baselines import Policy, terminal_action
from autolab.sim.datasets import Pool
from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig


def run_episode(pool: Pool, cfg: TaskConfig, policy: str | Policy, seed: int,
                policy_kwargs: dict | None = None, max_steps: int = 500,
                assumed_cfg: TaskConfig | None = None, state_cls: type = AgentState) -> dict:
    t0 = time.time()
    task = LabTask(pool, cfg)
    env_rng = np.random.default_rng([seed, 1])
    if isinstance(policy, str):
        from autolab.agents.registry import make_policy
        policy_name = policy
        policy = make_policy(policy_name, **(policy_kwargs or {}))
    else:
        policy_name = getattr(policy, "name", type(policy).__name__)
    policy.reset(np.random.default_rng([seed, 3]))
    model = AgentModel.from_task(task if assumed_cfg is None else LabTask(pool, assumed_cfg))
    state = state_cls(pool.X, model, np.random.default_rng([seed, 4]))

    def do_measure(k):
        state.observe(k, *task.measure(k, env_rng))

    # shared random initial design
    for k in np.random.default_rng([seed, 2]).choice(pool.K, size=cfg.n_init, replace=False):
        do_measure(int(k))

    for _ in range(max_steps):
        action = policy.act(state)
        if action[0] != "measure":
            break
        do_measure(action[1])
    else:  # safety net: force a terminal decision
        action = terminal_action(state)

    committed = action[0] == "commit"
    k = action[1] if committed else -1
    reward = task.commit_reward(k) if committed else 0.0
    oracle = task.oracle_value()
    return dict(
        dataset=pool.name, policy=policy_name, seed=seed,
        net_utility=reward - state.spent,          # payoff - commit cost - experiment spend
        # undefined when even an all-knowing agent earns nothing (commit cost >= payoff)
        frac_oracle=(reward - state.spent) / oracle if oracle > 0 else np.nan,
        spend=state.spent,
        n_measure=state.n_attempts,
        n_fail=state.n_fail,
        committed=committed,
        hit_target=bool(committed and pool.f[k] >= task.tau),
        regret=float(pool.f.max() - pool.f[k]) if committed else np.nan,
        wall_time=time.time() - t0,
        final_noise_var=state.model.noise_var,
        final_fail_prob=state.model.fail_prob,
        final_outlier_prob=state.model.outlier_prob,
    )
