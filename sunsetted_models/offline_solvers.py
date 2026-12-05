"""The nine offline solvers vs. GP-EI, MCTS and the one-step rule in Keira's simulator.

    python experiments/offline_solvers_solve.py              # first: solve offline (writes results/solved/)
    python experiments/offline_solvers.py --seeds 250

Same simulator, TaskConfig (default costs) and seeds as every other study
in experiments/, so every comparison is paired. Writes results/benchmark.csv and
results/benchmark_summary.txt.
"""
from __future__ import annotations

import argparse
import os


from autolab.paths import results
from autolab.analysis.grid import DATASETS, TaskConfig, paired_difference, run_grid, summarize

from autolab.agents.offline_solvers.solvers import ALL_METHODS
from autolab.agents.offline_solvers.storage import check_models

RESULTS = str(results("offline_solvers"))
SOLVED = os.path.join(RESULTS, "solved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--n_sims", type=int, default=200, help="MCTS simulations per decision")
    a = ap.parse_args()

    check_models([os.path.join(SOLVED, f"{ds}_{mt}.pkl") for ds in a.datasets for mt in a.methods],
                 regenerate="python experiments/offline_solvers_solve.py")
    cfg = TaskConfig()
    jobs = []
    for ds in a.datasets:
        for s in range(a.seeds):
            jobs += [(ds, cfg, "ei", s, None), (ds, cfg, "mcts", s, {"n_sims": a.n_sims}),
                     (ds, cfg, "voi_rule", s, None)]
            for mt in a.methods:
                jobs.append((ds, cfg, f"pomdp_{mt}", s, {"path": os.path.join(SOLVED, f"{ds}_{mt}.pkl")}))
    df = run_grid(jobs)
    df.to_csv(os.path.join(RESULTS, "benchmark.csv"), index=False)

    fmt = lambda v: f"{v:.3f}"
    cols = ["dataset", "policy", "net_utility", "net_se", "hit_target", "abandon", "n_measure", "sec", "n"]
    summ = summarize(df)[cols].sort_values(["dataset", "net_utility"], ascending=[True, False])
    text = summ.to_string(index=False, float_format=fmt) + "\n"
    for other, label in (("mcts", "MCTS"), ("voi_rule", "one-step rule"), ("ei", "GP-EI")):
        rows = []
        for mt in a.methods:
            d = paired_difference(df, f"pomdp_{mt}", other)
            d.insert(1, "method", mt)
            rows.append(d)
        import pandas as pd
        text += (f"\nPaired difference in net utility, method - {label} (same seeds):\n"
                 + pd.concat(rows).sort_values(["dataset", "diff"], ascending=[True, False])
                 .to_string(index=False, float_format=fmt) + "\n")
    with open(os.path.join(RESULTS, "benchmark_summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
