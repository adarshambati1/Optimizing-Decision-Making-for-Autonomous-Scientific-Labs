"""Robustness analysis (ADM section 14.3): agents in worlds that differ from the model they assume.

    python experiments/robustness.py --seeds 100

Section 14.3: keep the policy's planning model fixed, and evaluate it in
environments that deviate from that model (its Figure 14.4 plots performance
as one true parameter moves away from the assumed value). Here the agent's
model (AgentModel) is always built from Keira's default TaskConfig:
noise = 1 x replicate noise, 5% outliers, 10% failed experiments. The
simulated world (LabTask) varies one thing at a time:

    noise_x0.5, noise_x2, noise_x4   true reading noise, as a multiple of the replicate noise
    outlier_0, outlier_0.2           true share of outlier readings
    fail_0, fail_0.3                 true share of failed experiments
    init_1, init_10                  random initial experiments (default 3). A protocol change,
                                     shared by the world and the agent, not a mismatch
    known_noise_x0.5/x2/x4           the same noise levels, but the agent is told the truth:
                                     separates "the world got harder" from "the model is wrong"
    default                          no change (the benchmark every other folder runs)

Everything else follows Keira's run_episode exactly (same seeds, same initial
design, same scoring); with no mismatch it reproduces run_episode, which the
tests check.

Writes results/robustness.csv and results/robustness_summary.txt.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.studies.robustness import AGENTS, CONDITIONS, make_agent, paired, run_mismatched  # noqa: E402

RESULTS = str(results("validation"))

_POOLS: dict = {}


def job(args):
    ds, cond, agent, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    true_kw, assumed_kw = CONDITIONS[cond]
    r = run_mismatched(_POOLS[ds], TaskConfig(**true_kw), TaskConfig(**assumed_kw), make_agent(agent), seed)
    return dict(dataset=ds, condition=cond, agent=agent, seed=seed, **r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    jobs = [(ds, c, ag, s) for ds in a.datasets for c in a.conditions for ag in a.agents for s in range(a.seeds)]
    jobs.sort(key=lambda j: j[2] != "mcts")
    out = []
    with mp.Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            out.append(r)
            if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                print(f"\r{i + 1}/{len(jobs)} campaigns", end="", flush=True)
    print()
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, "robustness.csv"), index=False)

    fmt = lambda v: f"{v:.3f}"
    tab = df.groupby(["dataset", "condition", "agent"]).net_utility.mean().unstack("agent")[a.agents]
    exp = df.groupby(["dataset", "condition", "agent"]).n_measure.mean().unstack("agent")[a.agents]
    text = (f"{a.seeds} paired seeds per (dataset, condition, agent). Agent's model: Keira's defaults unless the\n"
            "condition says otherwise (see robustness.py). Mean net utility:\n\n"
            + tab.to_string(float_format=fmt) + "\n\nMean experiments run:\n\n" + exp.to_string(float_format=fmt) + "\n")
    rows = []
    for ag in a.agents:
        for c in a.conditions:
            if c == "default":
                continue
            for ds, (m, se) in paired(df, ag, c).items():
                rows.append(dict(agent=ag, condition=c, dataset=ds, change=m, se=se, z=m / se if se > 0 else np.nan))
    ch = pd.DataFrame(rows)
    ch.to_csv(os.path.join(RESULTS, "robustness_changes.csv"), index=False)
    text += ("\nChange in net utility from the default world, paired by seed:\n\n"
             + ch.pivot_table(index=["dataset", "condition"], columns="agent", values="change")[a.agents]
             .to_string(float_format=fmt) + "\n")
    with open(os.path.join(RESULTS, "robustness_summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
