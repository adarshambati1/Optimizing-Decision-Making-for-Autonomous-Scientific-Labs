"""Agents that ESTIMATE the lab's noise, failure and outlier rates instead of being told them.

    python experiments/estimated_model.py                 # 250 paired seeds (the leaderboard's)
    python experiments/estimated_model.py --seeds 3       # quick smoke run

Every other study hands the agent the simulator's observation model. Here each agent
runs under three arms, in worlds that differ from the project defaults one setting at a
time (the robustness study's conditions, experiments/robustness.py):

    fixed      the agent assumes the defaults, whatever the world is (the robustness study)
    estimated  the agent starts from the defaults as a prior guess and estimates noise,
               failure and outlier rates from its own readings (autolab.sim.estimate)
    known      the agent is told the true world (what every other study does)

The planners are unchanged; only the model they read changes. Paired seeds throughout.
Writes results/estimated_model/{campaigns.csv, summary.txt}.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.estimate import EstimatingState  # noqa: E402
from autolab.sim.pomdp import AgentState, TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402
from autolab.studies.robustness import make_agent as robustness_agent  # noqa: E402

RESULTS = results("estimated_model")
# bc_mcts (offline RL) was sunsetted; results/estimated_model/ still has its rows
AGENTS = ["ei", "voi_rule", "pandora_stop", "fs2", "mcts", "gate"]
CONDITIONS = {
    "default": {}, "noise_x0.5": {"noise_scale": 0.5}, "noise_x2": {"noise_scale": 2.0},
    "noise_x4": {"noise_scale": 4.0}, "outlier_0": {"outlier_prob": 0.0}, "outlier_0.2": {"outlier_prob": 0.2},
    "fail_0": {"fail_prob": 0.0}, "fail_0.3": {"fail_prob": 0.3},
}
ARMS = ("fixed", "estimated", "known")


def make_agent(name):
    if name in ("pandora_stop", "fs2"):            # the leaderboard's configurations
        from autolab.agents.registry import make_policy
        return make_policy(name)
    return robustness_agent(name)


_POOLS: dict = {}


def job(args):
    ds, cond, arm, agent, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    world = TaskConfig(**CONDITIONS[cond])
    assumed = world if arm == "known" else TaskConfig()
    state_cls = EstimatingState if arm == "estimated" else AgentState
    r = run_episode(_POOLS[ds], world, make_agent(agent), seed, assumed_cfg=assumed, state_cls=state_cls)
    pool = _POOLS[ds]
    return dict(dataset=ds, condition=cond, arm=arm, agent=agent, seed=seed, net_utility=r["net_utility"],
                n_measure=r["n_measure"], hit_target=r["hit_target"], committed=r["committed"],
                noise_ratio=r["final_noise_var"] / (world.noise_scale * pool.replicate_sd) ** 2,
                fail_est=r["final_fail_prob"], outlier_est=r["final_outlier_prob"], wall_time=r["wall_time"])


def jobs(a):
    out = []
    for ds in a.datasets:
        for c in a.conditions:
            for arm in ARMS:
                if c == "default" and arm == "known":     # same as fixed
                    continue
                out += [(ds, c, arm, ag, s) for ag in a.agents for s in range(a.seeds)]
    out.sort(key=lambda j: j[3] not in ("mcts",))     # slowest first
    return out


def summarize(df: pd.DataFrame) -> str:
    d = df.copy()
    d = pd.concat([d, d[(d.condition == "default") & (d.arm == "fixed")].assign(arm="known")])
    agents = [a for a in AGENTS if a in set(d.agent)]
    out = [f"{d.seed.nunique()} paired seeds per (dataset, condition, arm, agent). fixed = assumes the defaults; "
           "estimated = estimates noise/failure/outlier rates online from a default prior; known = told the truth.\n"]

    # 1. mean net utility by condition x arm, averaged over datasets
    m = d.groupby(["condition", "arm", "agent"]).net_utility.mean().unstack("agent")[agents]
    out.append("Mean net utility (average of datasets):\n" + m.to_string(float_format=lambda v: f"{v:.3f}") + "\n")

    # 2. paired: estimated - fixed and known - estimated, pooled over mismatched conditions
    piv = d.pivot_table(index=["dataset", "condition", "agent", "seed"], columns="arm", values="net_utility")
    piv = piv.reset_index()
    rows = []
    for (c, ag), g in piv.groupby(["condition", "agent"]):
        for name, x in (("estimated-fixed", g.estimated - g.fixed), ("known-estimated", g.known - g.estimated)):
            by_seed = x.groupby(g.seed).mean()
            se = by_seed.std(ddof=1) / np.sqrt(len(by_seed))
            rows.append(dict(condition=c, agent=ag, contrast=name, diff=x.mean(), z=x.mean() / se if se > 0 else 0))
    t = pd.DataFrame(rows)
    for name in ("estimated-fixed", "known-estimated"):
        p = t[t.contrast == name].pivot(index="condition", columns="agent", values="diff")[agents]
        z = t[t.contrast == name].pivot(index="condition", columns="agent", values="z")[agents]
        cell = p.map(lambda v: f"{v:+.3f}") + z.map(lambda v: f" ({v:+.1f})")
        out.append(f"Paired difference {name} (z), averaged over datasets:\n" + cell.to_string() + "\n")

    # 3. ranking stability: Spearman of agent means, known vs estimated, per condition
    lines = []
    for c, g in d.groupby("condition"):
        mm = g.groupby(["arm", "agent"]).net_utility.mean().unstack("arm")
        lines.append(f"  {c:12s} known vs estimated {mm.known.corr(mm.estimated, method='spearman'):+.2f}   "
                     f"known vs fixed {mm.known.corr(mm.fixed, method='spearman'):+.2f}")
    out.append("Spearman rank correlation of the agents' mean scores:\n" + "\n".join(lines) + "\n")

    # 4. stopping still matters? gap between best stopping agent and never-stop GP-EI per arm
    gap = d.groupby(["arm", "agent"]).net_utility.mean().unstack("agent")
    best = gap.drop(columns="ei").max(1)
    out.append("Best stopping agent minus never-stop GP-EI (all conditions and datasets):\n"
               + "\n".join(f"  {arm:9s} {best[arm] - gap.loc[arm, 'ei']:+.3f} (best: "
                           f"{gap.drop(columns='ei').loc[arm].idxmax()})" for arm in ARMS) + "\n")

    # 5. estimator accuracy
    e = df[df.arm == "estimated"]
    acc = e.groupby("condition").agg(noise_est_over_true=("noise_ratio", "median"),
                                     fail_est=("fail_est", "mean"), outlier_est=("outlier_est", "mean"))
    out.append("Estimator at the end of the campaign (median estimated/true noise variance; mean rates):\n"
               + acc.to_string(float_format=lambda v: f"{v:.3f}") + "\n")
    out.append("Experiments run, mean:\n" + d.groupby(["arm", "agent"]).n_measure.mean().unstack("agent")[agents]
               .to_string(float_format=lambda v: f"{v:.1f}") + "\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    a = ap.parse_args()
    js = jobs(a)
    rows = []
    with mp.Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(job, js, chunksize=2)):
            rows.append(r)
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(js)} campaigns", flush=True)
    df = pd.DataFrame(rows).sort_values(["dataset", "condition", "arm", "agent", "seed"])
    df.to_csv(RESULTS / "campaigns.csv", index=False)
    text = summarize(df)
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
