"""Figure 3's data: the free-experiment convergence study for the 11 paper agents, run fresh.

    python paper_figures/figure_3/run_convergence.py

Uses experiments/convergence.py unchanged (no-cost task, cap 50, seeds 0-249 per dataset, the
same 250 seeds per dataset as the leaderboard; seeds 0-99 overlap results/convergence/campaigns.csv). All 11 agents are run with today's code so the
figure comes from one code version. Writes only inside this folder: data/campaigns.csv.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.environ["AUTOLAB_RESULTS"] = str(HERE / "data" / "_scratch")   # convergence.py's results() dir
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"                         # no .pyc files outside this folder
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "experiments"))

import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402

import pandas as pd  # noqa: E402

import convergence  # noqa: E402
from autolab.sim.datasets import DATASETS  # noqa: E402

AGENTS = ["ei", "kg", "voi_rule", "kg_stop_1", "pandora_stop", "ucb_lcb_4",
          "fs2", "bb2", "ss2", "mcts", "gate_hard_voi"]
SEEDS = 250


def main():
    jobs = [(a, ds, s) for a in AGENTS for ds in DATASETS for s in range(SEEDS)]
    jobs.sort(key=lambda j: j[0] not in ("mcts", "ss2"))   # slowest first
    with mp.Pool(os.cpu_count()) as pool:
        rows = list(pool.imap_unordered(convergence.job, jobs, chunksize=2))
    df = pd.DataFrame(rows).sort_values(["agent", "dataset", "seed"])
    df.to_csv(HERE / "data" / "campaigns.csv", index=False)
    shutil.rmtree(HERE / "data" / "_scratch", ignore_errors=True)

    # how far today's code is from the committed run, for agents that run had
    old = pd.read_csv(REPO / "results" / "convergence" / "campaigns.csv")
    m = df.merge(old, on=["agent", "dataset", "seed"], suffixes=("_new", "_old"))
    m["differs"] = (m.identified_new != m.identified_old) | (m.n_measure_new != m.n_measure_old)
    print("campaigns differing from results/convergence (identified or n_measure):")
    print(m.groupby(["agent", "dataset"]).differs.sum().unstack().to_string())
    print(df.groupby(["agent", "dataset"]).identified.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
