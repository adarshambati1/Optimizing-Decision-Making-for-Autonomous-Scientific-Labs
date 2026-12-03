"""Learned stopping gate vs. MCTS vs. the GP-EI baseline on the three real pools.

    python experiments/gate_train.py --pools easy     # first: train on synthetic pools
    python experiments/gate_train.py --pools hard
    python experiments/gate_benchmark.py --seeds 50   # benchmarks every trained gate it finds

Same simulator, TaskConfig and seeds as experiments/baselines.py.
The gate never saw these pools during training.
"""
import argparse
import glob
import json
import os


from autolab.paths import results
from autolab.analysis.grid import DATASETS, TaskConfig, paired_difference, run_grid, summarize


RESULTS = str(results("gate"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--n_sims", type=int, default=200, help="MCTS simulations per decision")
    a = ap.parse_args()

    cfg = TaskConfig()
    kw = {"ei": None, "mcts": {"n_sims": a.n_sims}, "voi_rule": None}
    for path in sorted(glob.glob(os.path.join(RESULTS, "gate_weights_*.json"))):
        w = json.load(open(path))
        kw[f"gate_{w.get('tag', w['pools'])}"] = {"theta": w["theta"]}
    gates = ["voi_rule"] + [p for p in kw if p.startswith("gate")]
    jobs = [(ds, cfg, p, s, kw[p]) for ds in a.datasets for p in kw for s in range(a.seeds)]
    df = run_grid(jobs)
    df.to_csv(os.path.join(RESULTS, "gate_benchmark.csv"), index=False)

    fmt = lambda v: f"{v:.3f}"
    cols = ["dataset", "policy", "net_utility", "net_se", "hit_target", "abandon", "n_measure", "sec", "n"]
    text = summarize(df)[cols].to_string(index=False, float_format=fmt) + "\n"
    for g in gates:
        for other, label in (("mcts", "MCTS"), ("ei", "GP-EI")):
            text += (f"\nPaired difference in net utility, {g} - {label} (same seeds):\n"
                     + paired_difference(df, g, other).to_string(index=False, float_format=fmt) + "\n")
    with open(os.path.join(RESULTS, "gate_benchmark_summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
