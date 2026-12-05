"""Resolves every component the golden probes use, from the autolab package.

The probes only touch code through this dict, so a mismatch means behavior changed.
(Before the refactor, an equivalent adapter resolved the same names from the old
per-person folders; that is how golden.json was recorded.)
"""
from types import SimpleNamespace


def components():
    from autolab.paths import DATA_DIR, RESULTS_DIR   # probes.py points this at sunsetted_models/golden_snapshot/golden/inputs
    from autolab.sim.runner import run_episode
    from autolab.sim.datasets import DATASETS, load_pool
    from autolab.sim.pomdp import AgentModel, AgentState, LabTask, TaskConfig
    from autolab.sim.synthetic import synthetic_pool
    from autolab.sim import raw_data
    from autolab.agents.baselines import EIPolicy, terminal_action
    from autolab.agents.mcts import BeliefMCTS
    from autolab.agents.voi import VOIRulePolicy, voi_ratio
    from autolab.agents.gate import GatePolicy, features, gradient, p_continue, rollout
    from autolab.agents.offline_solvers import abstraction, policy as solver_policy, solvers, triangulation
    from autolab.agents.offline_rl import behavior, deploy, learners, logger, model_based, ope
    from autolab.agents.online.forward_search import ForwardSearch, ForwardSearchPolicy
    from autolab.agents.online.sparse_sampling import SparseSampling, SparseSamplingPolicy
    from autolab.agents.online.despot import Despot, DespotPolicy
    from autolab.agents.online.gap_search import GapSearch, GapSearchPolicy
    from autolab.agents.exploration import PickerPolicy, scores
    from autolab.analysis.stats import paired_difference, pareto, summarize
    from autolab.studies import robustness, trade as trade_study
    from autolab import tuning

    def run_mismatched(pool, true_cfg, assumed_cfg, policy, seed):
        return run_episode(pool, true_cfg, policy, seed, assumed_cfg=assumed_cfg)

    trade = SimpleNamespace(policy_names=trade_study.policy_names, make=trade_study.make, pareto=pareto)
    return dict(
        runner_run_episode=run_episode, run_mismatched=run_mismatched,
        DATASETS=DATASETS, load_pool=load_pool, BeliefMCTS=BeliefMCTS, EIPolicy=EIPolicy,
        terminal_action=terminal_action, AgentModel=AgentModel, AgentState=AgentState, LabTask=LabTask,
        TaskConfig=TaskConfig, paired_difference=paired_difference, summarize=summarize,
        GatePolicy=GatePolicy, VOIRulePolicy=VOIRulePolicy, features=features, p_continue=p_continue,
        rollout=rollout, synthetic_pool=synthetic_pool, voi_ratio=voi_ratio, gate_gradient=gradient,
        gate_weights_dir=str(RESULTS_DIR / "gate"),
        abstraction=abstraction, solvers=solvers, triangulation=triangulation, solver_policy=solver_policy,
        rl_logger=logger, rl_behavior=behavior, rl_ope=ope, rl_methods=learners,
        rl_model_based=model_based, rl_deploy=deploy, rl_models_dir=str(RESULTS_DIR / "offline_rl" / "models"),
        ForwardSearch=ForwardSearch, ForwardSearchPolicy=ForwardSearchPolicy,
        SparseSampling=SparseSampling, SparseSamplingPolicy=SparseSamplingPolicy,
        Despot=Despot, DespotPolicy=DespotPolicy, GapSearch=GapSearch, GapSearchPolicy=GapSearchPolicy,
        PickerPolicy=PickerPolicy, picker_scores=scores,
        robustness=robustness, trade=trade, cem=tuning, cem_results_dir=str(RESULTS_DIR / "tuning"),
        raw_data=raw_data, data_dir=str(DATA_DIR),
    )
