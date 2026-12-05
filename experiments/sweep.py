"""Parameter sweep: which agent wins as each simulator setting moves, and does reading it help?

    python experiments/sweep.py                  # 50 seeds per point (~25 min on 14 cores)
    python experiments/sweep.py --seeds 2        # quick smoke run
    python experiments/sweep.py --update --agents gate_hard gate_hard_voi   # rerun only these agents

One setting moves at a time; every other setting stays at its default. The world
and the agent's task model move together (information matched: every agent is told
the true value). Agents fitted ahead of time (gates, learned stoppers, model-based
offline RL) were fitted at the default settings and are NOT refit: they are reported
as "frozen" and drawn dashed by experiments/plots/sweep.py.

Which agent reads which setting comes from the information audit
(results/information_audit/access.csv); see TIER below.

Writes results/sweep/{sweep.csv, summary.txt}.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from dataclasses import asdict

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.agents.registry import make_policy  # noqa: E402
from autolab.paths import reference, results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

RESULTS = results("sweep")
DEFAULT = TaskConfig()
N_CAP = round(DEFAULT.budget / DEFAULT.cost)       # 50-experiment cap

# setting -> (values, how a value becomes a TaskConfig). Defaults are included in every list.
SWEEP = {
    # cost per experiment, budget scaled so the 50-experiment cap is unchanged
    "cost": ([0.002, 0.005, 0.01, 0.02, 0.04], lambda v: DEFAULT.with_(cost=v, budget=v * N_CAP)),
    # experiment cap (budget / cost) at the default cost
    "max_experiments": ([15, 25, 50, 75, 100], lambda v: DEFAULT.with_(budget=v * DEFAULT.cost)),
    "commit_cost": ([0.0, 0.05, 0.1, 0.2, 0.4], lambda v: DEFAULT.with_(commit_cost=v)),
    # spec = this quantile of the pool: 0.80 = top 20%, 0.99 = top 1%
    "tau_quantile": ([0.80, 0.90, 0.95, 0.98, 0.99], lambda v: DEFAULT.with_(tau_quantile=v)),
    "noise_scale": ([0.25, 0.5, 1.0, 2.0, 4.0], lambda v: DEFAULT.with_(noise_scale=v)),
    "fail_prob": ([0.0, 0.05, 0.1, 0.2, 0.4], lambda v: DEFAULT.with_(fail_prob=v)),
    "outlier_prob": ([0.0, 0.05, 0.1, 0.2, 0.3], lambda v: DEFAULT.with_(outlier_prob=v)),
    "n_init": ([1, 3, 5, 10], lambda v: DEFAULT.with_(n_init=int(v))),
}
DEFAULTS = {"cost": 0.01, "max_experiments": 50, "commit_cost": 0.1, "tau_quantile": 0.95,
            "noise_scale": 1.0, "fail_prob": 0.1, "outlier_prob": 0.05, "n_init": 3}

# The task-model field(s) an agent must read to know a setting (access.csv names).
# n_init is not a model field: every agent sees it only through the shared belief.
FIELD = {"cost": ["cost"], "max_experiments": ["budget", "cost"], "commit_cost": ["commit_cost"],
         "tau_quantile": ["tau"], "noise_scale": ["noise_var"], "fail_prob": ["fail_prob"],
         "outlier_prob": ["outlier_prob"], "n_init": []}

# One or two agents per information tier. The ch. 21 offline solvers and the model-based
# offline-RL agents are left out: their solved policies (.pkl) are not committed. Both are
# fitted at the defaults, like the frozen agents below.
GATE = str(reference("gate", "gate_weights_hard_voi.json"))
GATE_NOVOI = str(reference("gate", "gate_weights_hard.json"))
AGENTS = {
    # name: (label, fitted ahead of time?, builder)
    "ei": ("GP-EI baseline", False, lambda: make_policy("ei")),
    "mcts": ("MCTS", False, lambda: make_policy("mcts", n_sims=200)),
    "voi_rule": ("One-step VOI rule", False, lambda: make_policy("voi_rule")),
    "pandora_stop": ("Pandora's Box stopping (Xie et al.)", False, lambda: make_policy("pandora_stop")),
    "fs2": ("Forward search d=2", False, lambda: make_policy("fs2")),
    "ss2": ("Sparse sampling d=2", False, lambda: make_policy("ss2")),
    "gate_hard_voi": ("Learned gate (+VOI)", True,
                      lambda: make_policy("gate", theta=json.load(open(GATE))["theta"])),
    "gate_hard": ("Learned gate (no cost input)", True,
                  lambda: make_policy("gate", theta=json.load(open(GATE_NOVOI))["theta"])),
    "learned_bc_mcts": ("Learned stopper (BC of MCTS)", True, lambda: make_policy(
        "learned_bc_mcts", path=str(reference("offline_rl", "models/bc_mcts.json")))),
    "learned_batch_q": ("Learned stopper (batch Q)", True, lambda: make_policy(
        "learned_batch_q", path=str(reference("offline_rl", "models/batch_q.json")))),
}


# agents added after the information audit ran: (model fields, state fields) read from their code
NOT_AUDITED = {"pandora_stop": ("commit_cost, cost, payoff, tau", "belief, measurable, model, tested")}


def tier(agent: str, setting: str, access: pd.DataFrame) -> str:
    """'reads' (its own code reads the setting live), 'ignores' (it doesn't), or 'belief'
    (n_init: no agent reads it directly). Agents fitted at the default settings get a
    'frozen_' prefix: they may read the value, but through a rule fitted at the default."""
    pre = "frozen_" if AGENTS[agent][1] else ""
    if not FIELD[setting]:
        return pre + "belief"
    model_f, state_f = NOT_AUDITED.get(agent) or (access.loc[agent, "model_fields"], access.loc[agent, "state_fields"])
    fields = set(f.strip() for f in str(model_f).split(","))
    # state.remaining / state.measurable are derived from the budget (see the audit)
    state = set(f.strip() for f in str(state_f).split(","))
    if setting == "max_experiments" and state & {"remaining", "measurable"}:
        return pre + "reads"
    return pre + ("reads" if fields & set(FIELD[setting]) else "ignores")


_POOLS = {}


def _job(args):
    """One campaign; returns one row per (setting, value) label that shares its config."""
    ds, labels, cfg_dict, agent, seed = args
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    r = run_episode(_POOLS[ds], TaskConfig(**cfg_dict), AGENTS[agent][2](), seed)
    return [{**r, "dataset": ds, "setting": st, "value": v, "agent": agent, "seed": seed} for st, v in labels]


def jobs(seeds, datasets, agents):
    """Every distinct config runs once. The default config sits in every setting's list, so its
    campaigns are run once and labeled under all 8 settings (same seeds -> identical results)."""
    configs = {}                                       # config -> [(setting, value), ...]
    for setting, (values, cfg) in SWEEP.items():
        for v in values:
            c = asdict(cfg(v))
            configs.setdefault(tuple(sorted(c.items())), (c, []))[1].append((setting, v))
    return [(ds, labels, c, a, s) for c, labels in configs.values()
            for ds in datasets for a in agents for s in range(seeds)]


def summarize(df: pd.DataFrame) -> str:
    """Per setting value and dataset: mean net utility minus GP-EI's (paired), and the winner."""
    lines = []
    key = ["setting", "value", "dataset", "seed"]
    base = df[df.agent == "ei"].set_index(key)["net_utility"]
    for (setting, value, ds), g in df.groupby(["setting", "value", "dataset"]):
        piv = g.pivot(index="seed", columns="agent", values="net_utility")
        means = piv.mean().sort_values(ascending=False)
        best, second = means.index[0], means.index[1]
        d = piv[best] - piv[second]
        z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else np.inf
        lines.append(f"{setting:16s} {value:<7g} {ds:14s} winner {best:22s} {means[best]:+.3f}  "
                     f"by {means[best] - means[second]:+.3f} over {second:22s} (z={z:.1f})")
    del base
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=list(AGENTS))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--update", action="store_true",
                    help="replace only these agents' rows in the existing sweep.csv (e.g. after refitting them)")
    args = ap.parse_args()

    js = jobs(args.seeds, args.datasets, args.agents)
    print(f"{len(js)} campaigns", flush=True)
    rows = []
    with mp.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, js, chunksize=4)):
            rows.extend(r)
            if (i + 1) % 200 == 0 or i + 1 == len(js):
                print(f"{i + 1}/{len(js)}", flush=True)
    df = pd.DataFrame(rows)
    if args.update:
        old = pd.read_csv(RESULTS / "sweep.csv")
        old = old[~(old.agent.isin(args.agents) & old.dataset.isin(args.datasets))]
        df = pd.concat([old, df], ignore_index=True)
    access = pd.read_csv(reference("information_audit", "access.csv")).set_index("agent")
    df["tier"] = [tier(a, s, access) for a, s in zip(df.agent, df.setting)]
    os.makedirs(RESULTS, exist_ok=True)
    keep = ["dataset", "setting", "value", "agent", "tier", "seed", "net_utility", "hit_target",
            "n_measure", "terminal", "wall_time"]
    df[[c for c in keep if c in df.columns]].sort_values(
        ["setting", "value", "dataset", "agent", "seed"]).to_csv(RESULTS / "sweep.csv", index=False)
    (RESULTS / "summary.txt").write_text(summarize(df) + "\n")
    print(f"wrote {RESULTS}", file=sys.stderr)


if __name__ == "__main__":
    main()
