"""Online belief-state planners (ADM ch. 22) vs. GP-EI, MCTS and the one-step rule.

    python experiments/online_planning.py --seeds 250
    python experiments/online_planning.py --seeds 250 --policies fs2 fs3   # a subset

Same simulator, default TaskConfig and seeds as every other benchmark in the
repo, so all comparisons are paired. Results are appended per policy to
results/benchmark.csv, so later planners can be added without rerunning these.

Policies:
    fs1, fs2, fs3        forward search to depth 1-3; the search also picks the experiment
    fs2_ei, fs3_ei       forward search decides only whether to continue; GP-EI picks
                         (fs1_ei is exactly the one-step rule, see the tests)
    ss2, ss3             sparse sampling to depth 2 (10 samples per action) / 3 (5 samples)
    ss2_ei, ss3_ei       the same, deciding only whether to continue
    ss2_m3               depth 2 with only 3 samples, to show the optimism of small samples
    ds2, ds3             determinized sparse tree search, depth 2 / 3, 30 scenarios
    ds2_ei, ds3_ei       the same, deciding only whether to continue
    ds3_p100             depth 3 with 100 scenarios (nodes need >= 8 to branch)
    gs3, gs3_ei          gap heuristic search, depth 3, 30 searches per decision
    gs6                  gap heuristic search, depth 6, 60 searches per decision
"""
from __future__ import annotations

import argparse
import os


from autolab.paths import results
from autolab.analysis.grid import DATASETS, TaskConfig, paired_difference, run_grid, summarize

import pandas as pd

from autolab.agents.registry import ONLINE_PLANNERS

RESULTS = str(results("online_planning"))

PLANNERS = ONLINE_PLANNERS   # defined once, in autolab.agents.registry
BASELINES = {"ei": None, "mcts": {"n_sims": 200}, "voi_rule": None}


def write_summary(df: pd.DataFrame) -> str:
    fmt = lambda v: f"{v:.3f}"
    cols = ["dataset", "policy", "net_utility", "net_se", "hit_target", "abandon", "n_measure", "sec", "n"]
    text = summarize(df)[cols].sort_values(["dataset", "net_utility"], ascending=[True, False]) \
        .to_string(index=False, float_format=fmt) + "\n"
    planners = [p for p in df.policy.unique() if p not in BASELINES]
    for other, label in (("voi_rule", "one-step rule"), ("mcts", "MCTS"), ("ei", "GP-EI")):
        rows = []
        for p in planners:
            have = set(df.dataset[df.policy == p]) & set(df.dataset[df.policy == other])
            d = paired_difference(df[df.dataset.isin(have)], p, other)   # only datasets both were run on
            d.insert(1, "policy", p)
            rows.append(d)
        text += (f"\nPaired difference in net utility, policy - {label} (same seeds):\n"
                 + pd.concat(rows).sort_values(["dataset", "diff"], ascending=[True, False])
                 .to_string(index=False, float_format=fmt) + "\n")
    with open(os.path.join(RESULTS, "benchmark_summary.txt"), "w") as fh:
        fh.write(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--policies", nargs="+", default=list(BASELINES) + list(PLANNERS))
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    cfg = TaskConfig()
    kw = {**BASELINES, **{p: None for p in PLANNERS}}
    jobs = [(ds, cfg, p, s, kw[p]) for ds in a.datasets for s in range(a.seeds) for p in a.policies]
    # slow planners first so the pool stays busy at the end
    jobs.sort(key=lambda j: j[2] not in ("mcts", "fs3", "fs3_ei", "ss3", "ss3_ei", "ds3_p100", "ds3", "ds3_ei", "gs6"))
    new = run_grid(jobs)

    path = os.path.join(RESULTS, "benchmark.csv")
    if os.path.exists(path):                 # keep other policies' rows, replace these
        old = pd.read_csv(path)
        old = old[~(old.policy.isin(a.policies) & old.dataset.isin(a.datasets))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    print(write_summary(new))
