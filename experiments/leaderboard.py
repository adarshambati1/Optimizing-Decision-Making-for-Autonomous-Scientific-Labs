"""The baseline leaderboard: every agent, one task, one set of seeds.

    python experiments/leaderboard.py                       # the full run (about 1.5 hours on 10 cores)
    python experiments/leaderboard.py --resume              # continue an interrupted run
    python experiments/leaderboard.py --overwrite           # start the full run again from zero
    python experiments/leaderboard.py --seeds 2 --out /tmp/lb   # quick smoke run (never over the real results)
    python experiments/leaderboard.py --tables-only         # rebuild the tables from campaigns.csv, no new runs

The rules (docs/information_audit.md):
  * default task settings, the four real datasets, seeds 0-249 paired across all agents;
  * every agent in autolab.agents.catalogue except the second names of duplicate agents
    (never_ei = ei, voi_ei = voi_rule, mcts_mcts = mcts_cem_default = mcts) and the
    sunsetted families (SUNSETTED below: offline solvers, offline RL, tuned MCTS; their
    scripts are in sunsetted_models/); no LLM agent;
  * ranked by net utility averaged over the four datasets, each dataset weighted equally;
  * the all-knowing agent (knows every true score, commits to the best at no experiment
    cost) is a reference row, not ranked.

Needs the learned gates' weights; missing ones stop the run before it starts, with the
command that rebuilds them.

Writes to results/leaderboard/ (or --out):
  campaigns.csv        one row per campaign (appended as the run goes, so --resume can continue)
  by_dataset.csv       per agent and dataset: net utility (+ SE), hit rate, abandon rate,
                       experiments, seconds per decision
  ranking.csv          the ranking, with the audit's columns and notes
  summary.txt          the ranking as text, plus paired comparisons against the top agent,
                       MCTS and the one-step rule
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # one BLAS thread per worker, as in every benchmark
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.agents.catalogue import ALIASES, catalogue  # noqa: E402
from autolab.analysis.stats import paired_difference  # noqa: E402
from autolab.paths import reference, results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import LabTask, TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

CFG = TaskConfig()
FIELDS = ["agent", "dataset", "seed", "net_utility", "hit_target", "committed", "n_measure",
          "n_fail", "regret", "wall_time", "sec_per_decision"]


# families no longer part of the project (scripts moved to sunsetted_models/); not ranked
SUNSETTED = {"offline solver", "offline RL, learned stopper", "offline RL, model-based", "tuned MCTS"}


def agents() -> list[str]:
    return [n for n, e in catalogue().items() if n not in ALIASES and e.family not in SUNSETTED]


_POOLS, _CAT = {}, None


def job(args):
    global _CAT
    name, ds, seed = args
    if _CAT is None:
        _CAT = catalogue()
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    r = run_episode(_POOLS[ds], CFG, _CAT[name].build(ds), seed)
    decisions = r["n_measure"] - CFG.n_init + 1          # one per experiment it chose, plus the final one
    return dict(agent=name, dataset=ds, seed=seed, net_utility=r["net_utility"], hit_target=r["hit_target"],
                committed=r["committed"], n_measure=r["n_measure"], n_fail=r["n_fail"], regret=r["regret"],
                wall_time=r["wall_time"], sec_per_decision=r["wall_time"] / max(decisions, 1))


GATES = ("easy", "easy_voi", "hard", "hard_voi")   # the catalogue finds gates by file, so check all four


def preflight(names, datasets, every_agent: bool = False) -> None:
    """Stop before any campaign if a selected agent's saved model is missing.

    every_agent: also require all four gates, which would otherwise drop out of the
    catalogue without a word when their weight file is missing."""
    if every_agent:
        missing = [f"gate_{t}" for t in GATES if f"gate_{t}" not in catalogue()]
        if missing:
            raise SystemExit(f"the catalogue has no {', '.join(missing)} (its gate_weights_*.json is missing "
                             f"from {reference('gate', 'gate_weights_easy.json').parent})\n"
                             f"  regenerate with: python experiments/gate_train.py")


def repair(path: str) -> pd.DataFrame:
    """Drop rows a hard kill left unfinished, so --resume reruns those campaigns.

    A crash or kill can cut the file off in the middle of a row. Keep only complete rows
    (every field present, ending in a newline), rewrite the file, and return them."""
    with open(path, newline="") as fh:
        text = fh.read()
    lines = [ln for ln in text.split("\n") if ln]
    complete = lines if text.endswith("\n") else lines[:-1]     # a last line with no newline was cut off
    rows = list(csv.reader(complete))
    if not rows or rows[0] != FIELDS:
        raise SystemExit(f"{path} does not start with the expected header; not resuming from it")
    good = [r for r in rows[1:] if len(r) == len(FIELDS) and all(v != "" for v in r)]
    dropped = (len(lines) - 1) - len(good)
    if dropped:
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            w.writerows(good)
        os.replace(tmp, path)
        print(f"dropped {dropped} unfinished row(s) from {path}; those campaigns will rerun", flush=True)
    return pd.read_csv(path)


def oracle(datasets) -> dict:
    return {ds: LabTask(load_pool(ds), CFG).oracle_value() for ds in datasets}


def tables(df: pd.DataFrame, datasets) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    cat = catalogue()
    g = df.groupby(["agent", "dataset"])
    by = g.agg(net_utility=("net_utility", "mean"),
               net_se=("net_utility", lambda x: x.std(ddof=1) / len(x) ** 0.5),
               hit_target=("hit_target", "mean"),
               abandon=("committed", lambda x: 1 - x.mean()),
               experiments=("n_measure", "mean"),
               sec_per_decision=("sec_per_decision", "median"),
               n=("seed", "count")).reset_index()

    wide = by.pivot(index="agent", columns="dataset", values="net_utility")[list(datasets)]
    # every dataset uses the same seeds, so average each seed over the datasets first and take
    # the standard error across seeds (keeps any correlation between datasets on the same seed)
    per_seed = df.groupby(["agent", "seed"]).net_utility.mean().unstack()
    rank = pd.DataFrame({
        "overall": wide.mean(axis=1),                                   # each dataset weighted equally
        "overall_se": per_seed.std(axis=1, ddof=1) / np.sqrt(per_seed.count(axis=1)),
    }).join(wide)
    rank["experiments"] = by.groupby("agent").experiments.mean()
    rank["sec_per_decision"] = by.groupby("agent").sec_per_decision.median()
    for col in ("family", "decides", "fitted_on", "note"):
        rank[col] = [getattr(cat[a], col) for a in rank.index]
    rank = rank.sort_values("overall", ascending=False)
    rank.insert(0, "rank", range(1, len(rank) + 1))
    rank.index.name = "agent"

    orc = oracle(datasets)
    fmt = lambda v: f"{v:.3f}"
    n = int(by.n.min())
    text = (f"Leaderboard: net utility, default settings, {n} paired seeds per dataset, "
            f"ranked by the average over {', '.join(datasets)} (equal weight).\n\n"
            + rank.drop(columns=["decides"]).to_string(float_format=fmt) + "\n\n"
            + "Reference, not ranked: the all-knowing agent  "
            + "  ".join(f"{ds} {v:.3f}" for ds, v in orc.items())
            + f"  (average {np.mean(list(orc.values())):.3f})\n")
    top = rank.index[0]
    refs = {top: f"the top agent ({top})"}                      # dict: the top agent may be one of the others
    refs.setdefault("mcts", "MCTS")
    refs.setdefault("voi_rule", "the one-step rule")
    for ref, label in refs.items():
        if ref not in rank.index or len(rank) < 2:          # not in this run, or nothing to compare with
            continue
        rows = []
        for a in rank.index:
            if a == ref:
                continue
            d = paired_difference(df.rename(columns={"agent": "policy"}), a, ref)
            rows.append(dict(agent=a, **{f"{r.dataset}": f"{r['diff']:+.3f} (z {r.z:+.1f})" for _, r in d.iterrows()}))
        text += (f"\nPaired difference in net utility, agent - {label}, same seeds (|z| >= 2: significant):\n"
                 + pd.DataFrame(rows).set_index("agent")[list(datasets)].to_string() + "\n")
    return by, rank.reset_index(), text


def run(path: str, names: list[str], a) -> None:
    """Run every campaign not yet in campaigns.csv, appending each row as it finishes."""
    done = set()
    if a.resume and os.path.exists(path):
        prev = repair(path)
        done = set(zip(prev.agent, prev.dataset, prev.seed))
    elif os.path.exists(path):
        if not a.overwrite:
            raise SystemExit(f"{path} already exists. Pass --resume to continue it, --overwrite to start "
                             f"it again from zero, or --tables-only to rebuild the tables from it, or "
                             f"--out <folder> to write a test run somewhere else.")
        os.remove(path)                                   # a fresh run starts a fresh file
    jobs = [(n, ds, s) for n in names for ds in a.datasets for s in range(a.seeds) if (n, ds, s) not in done]
    slow = ("mcts", "ss3", "gs", "ds3", "fs3")
    jobs.sort(key=lambda j: not j[0].startswith(slow))      # slow agents first, so the end is quick
    print(f"{len(jobs)} campaigns to run ({len(done)} already done)", flush=True)

    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh, mp.Pool(a.workers or os.cpu_count()) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            w.writerow(r)
            fh.flush()                                    # every row on disk as soon as it is done
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(jobs)} campaigns", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=250)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=None, help="default: every agent in the catalogue")
    ap.add_argument("--out", default=None, help="output folder (default results/leaderboard)")
    ap.add_argument("--resume", action="store_true", help="skip campaigns already in campaigns.csv")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing campaigns.csv and start again")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--tables-only", action="store_true",
                    help="run nothing; rebuild by_dataset.csv, ranking.csv and summary.txt from campaigns.csv")
    a = ap.parse_args()

    out = a.out or str(results("leaderboard"))
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "campaigns.csv")
    names = a.agents or agents()
    unknown = set(names) - set(catalogue())
    if unknown:
        raise SystemExit(f"unknown agents: {sorted(unknown)}")
    sunset = sorted(n for n in names if catalogue()[n].family in SUNSETTED)
    if sunset:
        raise SystemExit(f"sunsetted agents, not on the leaderboard: {sunset}")

    if a.tables_only:
        if not os.path.exists(path):
            raise SystemExit(f"{path} does not exist; run the leaderboard first")
    else:
        preflight(names, a.datasets, every_agent=a.agents is None)
        run(path, names, a)

    df = pd.read_csv(path)
    df = df[df.agent.isin(names) & df.dataset.isin(a.datasets) & (df.seed < a.seeds)]
    by, rank, text = tables(df, a.datasets)
    by.to_csv(os.path.join(out, "by_dataset.csv"), index=False)
    rank.to_csv(os.path.join(out, "ranking.csv"), index=False)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
