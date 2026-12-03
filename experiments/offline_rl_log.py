"""Generate the offline-RL dataset: logged campaigns on made-up pools.

    python experiments/offline_rl_log.py                  # full dataset (about 30 s on 10 cores)
    python experiments/offline_rl_log.py --scale 0.05     # quick smoke run

The behaviors, seeds and table formats are documented in autolab/agents/offline_rl/logger.py.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402

import pandas as pd  # noqa: E402

from autolab.agents.offline_rl.logger import DATA, build_jobs, run_campaign  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every campaign count")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=DATA)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    jobs = build_jobs(a.scale)
    # MCTS campaigns are slow, so start them first
    jobs.sort(key=lambda j: j[0] != "mcts")
    tr, me, ca = [], [], []
    with mp.Pool(a.workers or os.cpu_count()) as pool:
        for i, (r, m, c) in enumerate(pool.imap_unordered(run_campaign, jobs, chunksize=2)):
            tr += r
            me += m
            ca.append(c)
            print(f"\r{i + 1}/{len(jobs)} campaigns", end="", flush=True)
    print()
    for name, rows in (("transitions", tr), ("measurements", me), ("campaigns", ca)):
        df = pd.DataFrame(rows).sort_values(["campaign"] + (["t"] if name == "transitions" else
                                                           ["step"] if name == "measurements" else []),
                                            kind="stable")
        df.to_csv(os.path.join(a.out, f"{name}.csv.gz"), index=False)
        print(f"  {name}: {len(df)} rows")
