"""LLM agent vs. MCTS vs. the GP-EI baseline, on the same seeds.

    python experiments/llm.py --mock --seeds 3      # no API key, no cost: tests the pipeline
    python experiments/llm.py --seeds 5             # real run (needs ANTHROPIC_API_KEY)
    python experiments/llm.py --seeds 5 --names real   # LLM also sees real feature names

Requires: numpy scipy pandas anthropic.

All three agents play Keira's POMDP (autolab.sim) through her
run_episode, with her default TaskConfig. Only the decision rule differs.
Every LLM decision and its stated reason is logged to results/llm_decisions.jsonl.

A real run makes one API call per decision: up to 47 per campaign after the
3 shared initial measurements, so seeds x datasets x ~10-47 calls in total.
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from autolab.agents.llm import DEFAULT_MODEL, LLMPolicy, MockClient
from autolab.analysis.grid import DATASETS, TaskConfig, paired_difference, run_grid, summarize
from autolab.paths import results
from autolab.sim.datasets import load_pool
from autolab.sim.runner import run_episode

RESULTS = str(results("llm"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--names", default="anonymized", choices=["anonymized", "real"],
                    help="anonymized hides feature names and the material from the LLM")
    ap.add_argument("--mock", action="store_true", help="fake LLM: tests the pipeline with no API calls")
    ap.add_argument("--n_sims", type=int, default=200, help="MCTS simulations per decision")
    ap.add_argument("--threads", type=int, default=4, help="concurrent LLM campaigns")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    cfg = TaskConfig()
    llm_name = "llm_mock" if a.mock else "llm"
    tag = "mock" if a.mock else f"{a.model}_{a.names}"

    # 1. GP-EI and MCTS (Keira's parallel runner)
    jobs = [(ds, cfg, p, s, {"n_sims": a.n_sims} if p == "mcts" else None)
            for ds in a.datasets for p in ("ei", "mcts") for s in range(a.seeds)]
    df = run_grid(jobs)

    # 2. the LLM agent, same seeds
    if a.mock:
        client = MockClient()
    else:
        import anthropic
        client = anthropic.Anthropic()

    log_path = os.path.join(RESULTS, f"llm_decisions_{tag}.jsonl")
    log_lock = threading.Lock()
    open(log_path, "w").close()

    def log(row):
        with log_lock, open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    pools = {ds: load_pool(ds) for ds in a.datasets}

    def one(job):
        ds, seed = job
        pool = pools[ds]
        p = LLMPolicy(model=a.model, effort=a.effort, names=a.names, feature_names=pool.feature_names,
                      dataset=ds, client=client, log=log, log_meta={"dataset": ds, "seed": seed})
        p.name = llm_name                          # "llm" or "llm_mock" in the results
        r = run_episode(pool, cfg, p, seed)
        r.update(llm_calls=p.n_calls, llm_invalid=p.n_invalid,
                 in_tokens=p.in_tokens, out_tokens=p.out_tokens)
        print(f"  {ds} seed {seed}: net {r['net_utility']:+.2f} after {r['n_measure']} experiments", flush=True)
        return r

    with ThreadPoolExecutor(a.threads) as ex:
        llm_rows = list(ex.map(one, [(ds, s) for ds in a.datasets for s in range(a.seeds)]))
    llm = pd.DataFrame(llm_rows)
    df = pd.concat([df, llm], ignore_index=True)
    df.to_csv(os.path.join(RESULTS, f"llm_benchmark_{tag}.csv"), index=False)

    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    cols = ["dataset", "policy", "net_utility", "net_se", "hit_target", "abandon", "n_measure", "n"]
    text = (f"LLM: {'MOCK (not a real LLM)' if a.mock else a.model}, effort {a.effort}, "
            f"feature names {a.names}, {a.seeds} seeds\n\n"
            + summarize(df)[cols].to_string(index=False, float_format=fmt)
            + f"\n\nPaired difference in net utility, {llm_name} - MCTS (same seeds):\n"
            + paired_difference(df, llm_name, "mcts").to_string(index=False, float_format=fmt)
            + f"\n\nPaired difference in net utility, {llm_name} - GP-EI (same seeds):\n"
            + paired_difference(df, llm_name, "ei").to_string(index=False, float_format=fmt)
            + f"\n\nLLM calls: {int(llm.llm_calls.sum())}, invalid or refused: {int(llm.llm_invalid.sum())}, "
              f"tokens in/out: {int(llm.in_tokens.sum())}/{int(llm.out_tokens.sum())}\n")
    with open(os.path.join(RESULTS, f"llm_summary_{tag}.txt"), "w") as fh:
        fh.write(text)
    print("\n" + text)
