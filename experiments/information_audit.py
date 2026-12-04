"""Information audit: what every agent is told, what it reads, and what it responds to.

    python experiments/information_audit.py                 # 20 seeds per dataset
    python experiments/information_audit.py --seeds 3       # quick smoke run

Two measurements, both on the same paired seeds as every benchmark:

1. Access log. Each agent's view of the campaign (its AgentState, the AgentModel
   inside it, and the GP belief) is wrapped so every field the agent's own code
   reads is recorded. The simulator's bookkeeping (belief updates, budget
   accounting) runs on the real objects and is not counted. Derived fields are
   listed under their own names (`state.remaining` = budget - spent,
   `state.measurable` = untested candidates still affordable).

2. Sensitivity test. The world stays at the default settings; only the model
   the agent is *told* changes, one setting at a time (runner's `assumed_cfg`).
   A campaign "changed" if the agent's sequence of decisions differs from the
   default run on the same seed. Settings:
       repeat       the default again (checks the agent is deterministic per seed)
       cost         0.02 per experiment, budget 1.0 (twice the cost, same 50-experiment cap)
       commit_cost  0.3 instead of 0.1
       noise        reading noise told as twice the real level
       budget       0.25 (a 25-experiment cap instead of 50)
   Changing the told noise also changes the shared GP belief update, so every
   agent sees it through the belief; the access log tells whether the agent's
   own logic reads it too.

Writes results/information_audit/{access.csv, sensitivity.csv, campaigns.csv, summary.txt}.
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
from dataclasses import asdict

import numpy as np
import pandas as pd

from autolab.agents.baselines import Policy
from autolab.agents.exploration import PICKERS, STOPS
from autolab.agents.offline_rl.model_based import KINDS
from autolab.agents.offline_solvers.solvers import ALL_METHODS
from autolab.agents.registry import ONLINE_PLANNERS, make_policy
from autolab.paths import reference, results
from autolab.sim.datasets import DATASETS, load_pool
from autolab.sim.pomdp import TaskConfig
from autolab.sim.runner import run_episode

RESULTS = str(results("information_audit"))
LEARNED = ["bc_voi", "bc_mcts", "batch_q", "fitted_q"]

DEFAULT = TaskConfig()
SETTINGS = {
    "default": DEFAULT,
    "repeat": DEFAULT,
    "cost": DEFAULT.with_(cost=0.02, budget=1.0),
    "commit_cost": DEFAULT.with_(commit_cost=0.3),
    "noise": DEFAULT.with_(noise_scale=2.0),
    "budget": DEFAULT.with_(budget=0.25),
}


# ------------------------------------------------------------------ the agents --
def catalogue() -> dict:
    """name -> (family, how it decides, builder(dataset) -> policy). Every agent in every study."""
    cat = {}

    def add(name, family, kind, build):
        cat[name] = (family, kind, build)

    live, fitted = "plans while it runs", "fitted ahead of time"
    add("ei", "baseline", live, lambda ds: make_policy("ei"))
    add("mcts", "baseline", live, lambda ds: make_policy("mcts", n_sims=200))
    add("voi_rule", "baseline", live, lambda ds: make_policy("voi_rule"))
    for s in STOPS:
        for p in PICKERS:
            add(f"{s}_{p}", "picker x stopper", live, lambda ds, n=f"{s}_{p}": make_policy(n))
    add("mcts_mcts", "picker x stopper", live, lambda ds: make_policy("mcts_mcts"))
    for n in ONLINE_PLANNERS:
        add(n, "online planner (ch. 22)", live, lambda ds, n=n: make_policy(n))
    for mt in ALL_METHODS:
        add(f"pomdp_{mt}", "offline solver (ch. 21)", fitted, lambda ds, mt=mt: make_policy(
            f"pomdp_{mt}", path=str(reference("offline_solvers", f"solved/{ds}_{mt}.pkl"))))
    for n in LEARNED:
        add(f"learned_{n}", "offline RL, learned stopper", fitted, lambda ds, n=n: make_policy(
            f"learned_{n}", path=str(reference("offline_rl", f"models/{n}.json"))))
    for k in KINDS:
        for mode in ("stop_only", "full"):
            add(f"model_{k}_{mode}", "offline RL, model-based", fitted,
                lambda ds, k=k, mode=mode: make_policy(f"model_{k}_{mode}", kind=k, mode=mode))
    for path in sorted(glob.glob(str(reference("gate", "gate_weights_easy.json").parent / "gate_weights_*.json"))):
        w = json.load(open(path))
        add(f"gate_{w.get('tag', w['pools'])}", "learned gate", fitted,
            lambda ds, th=w["theta"]: make_policy("gate", theta=th))
    from autolab import tuning
    add("mcts_cem_default", "tuned MCTS", live, lambda ds: tuning.make_policy(tuning.DEFAULT))
    for k in ("real", "synthetic"):
        params = json.load(open(reference("tuning", f"cem_best_{k}.json")))["params"]
        add(f"mcts_cem_{k}", "tuned MCTS", fitted, lambda ds, pr=params: tuning.make_policy(pr))
    return cat


# ------------------------------------------------------------------ the access log --
class _Proxy:
    """Forwards everything to the wrapped object and records which attributes are read.

    It passes for the wrapped class (so dataclasses.replace(model, ...) builds a real copy,
    as the tuned-MCTS wrapper does); the field-by-field reads replace() makes while copying
    are not counted, since the copy itself is then read through a new proxy."""

    def __init__(self, obj, prefix, log, children=()):
        object.__setattr__(self, "_o", obj)
        object.__setattr__(self, "_p", prefix)
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_kids", dict(children))

    def __getattr__(self, name):
        o, p, log, kids = (object.__getattribute__(self, k) for k in ("_o", "_p", "_log", "_kids"))
        caller = sys._getframe(1).f_code
        if not (caller.co_name == "replace" and caller.co_filename.endswith("dataclasses.py")):
            log.add(f"{p}.{name}")
        v = getattr(o, name)
        if name in kids:
            return proxy(v, name, log)
        return v

    def __setattr__(self, name, v):
        # an agent putting back a value it read (the tuned-MCTS wrapper restores state.model)
        # must store the real object, or the simulator would end up working on a proxy
        if isinstance(v, _Proxy):
            v = object.__getattribute__(v, "_o")
        setattr(object.__getattribute__(self, "_o"), name, v)


_PROXY_TYPES = {}


def proxy(obj, prefix, log, children=()):
    """A recording proxy; for a dataclass, one that dataclasses.replace() accepts."""
    cls = type(obj)
    if not hasattr(cls, "__dataclass_fields__"):
        return _Proxy(obj, prefix, log, children)
    if cls not in _PROXY_TYPES:
        _PROXY_TYPES[cls] = type(f"Recording{cls.__name__}", (_Proxy,),
                                 {"__dataclass_fields__": cls.__dataclass_fields__,
                                  "__class__": property(lambda self, c=cls: c)})
    return _PROXY_TYPES[cls](obj, prefix, log, children)


class Audited(Policy):
    """Runs an agent on a recording view of its state and keeps its decisions."""

    def __init__(self, inner):
        self.inner, self.name = inner, getattr(inner, "name", type(inner).__name__)
        self.reads, self.trace = set(), []

    def reset(self, rng):
        self.inner.reset(rng)

    def act(self, state):
        a = self.inner.act(proxy(state, "state", self.reads, {"model": 1, "belief": 1}))
        self.trace.append(tuple(int(x) if isinstance(x, (np.integer, int)) else x for x in a))
        return a


_POOLS = {}
_CAT = None


def job(args):
    global _CAT
    name, ds, seed, setting = args
    if _CAT is None:
        _CAT = catalogue()
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    pol = Audited(_CAT[name][2](ds))
    r = run_episode(_POOLS[ds], DEFAULT, pol, seed, assumed_cfg=SETTINGS[setting])
    reward = r["net_utility"] + r["spend"]                # spend was counted at the told cost
    return dict(agent=name, dataset=ds, seed=seed, setting=setting, trace=json.dumps(pol.trace),
                reads=json.dumps(sorted(pol.reads)), n_measure=r["n_measure"], committed=r["committed"],
                hit_target=r["hit_target"], net_utility=reward - r["n_measure"] * DEFAULT.cost,
                sec_per_decision=r["wall_time"] / max(len(pol.trace), 1))


# ------------------------------------------------------------------ summaries --
MODEL_FIELDS = list(asdict(DEFAULT.__class__()).keys())


def summarize(df: pd.DataFrame, cat: dict) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    base = df[df.setting == "default"].set_index(["agent", "dataset", "seed"])
    sens = []
    for s in [k for k in SETTINGS if k != "default"]:
        d = df[df.setting == s].set_index(["agent", "dataset", "seed"])
        j = d.join(base, rsuffix="_base", how="inner")
        j["changed"] = j.trace != j.trace_base
        j["d_measure"] = j.n_measure - j.n_measure_base
        g = j.groupby(level="agent")
        sens.append(pd.DataFrame({"setting": s, "changed": g.changed.mean(),
                                  "d_experiments": g.d_measure.mean()}))
    sens = pd.concat(sens).reset_index()

    reads = df.groupby("agent").reads.apply(lambda x: sorted(set().union(*[json.loads(v) for v in x])))
    acc = pd.DataFrame({
        "family": [cat[a][0] for a in reads.index],
        "decides": [cat[a][1] for a in reads.index],
        "model_fields": [", ".join(r.split(".", 1)[1] for r in rs if r.startswith("model.")) for rs in reads],
        "state_fields": [", ".join(r.split(".", 1)[1] for r in rs if r.startswith("state.")) for rs in reads],
        "belief_fields": [", ".join(r.split(".", 1)[1] for r in rs if r.startswith("belief.")) for rs in reads],
        "sec_per_decision": base.groupby(level="agent").sec_per_decision.median().reindex(reads.index),
        "net_utility": base.groupby(level="agent").net_utility.mean().reindex(reads.index),
    }, index=reads.index)
    acc.index.name = "agent"

    # agents that make exactly the same decisions on every campaign
    same = {}
    for agent, row in base.trace.unstack(["dataset", "seed"]).iterrows():
        same.setdefault(tuple(row), []).append(agent)
    dup = sorted(tuple(sorted(v)) for v in same.values() if len(v) > 1)

    piv = sens.pivot(index="agent", columns="setting", values="changed")
    text = ("Share of campaigns whose decisions changed when the agent was told a different setting\n"
            "(world unchanged; 'repeat' should be 0 for a deterministic agent):\n\n"
            + piv.join(acc[["family"]]).sort_values(["family"]).to_string(float_format=lambda v: f"{v:.2f}")
            + "\n\nAgents with identical decisions on every campaign:\n"
            + ("\n".join("  " + " = ".join(d) for d in dup) or "  none") + "\n")
    return acc.reset_index(), sens, text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=None)
    a = ap.parse_args()

    cat = catalogue()
    names = a.agents or list(cat)
    jobs = [(n, ds, s, st) for n in names for ds in a.datasets for s in range(a.seeds) for st in SETTINGS]
    slow = ("mcts", "ss3", "gs6", "ds3")
    jobs.sort(key=lambda j: not j[0].startswith(slow))           # slow ones first
    out = []
    with mp.Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=4)):
            out.append(r)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(jobs)} campaigns", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, "campaigns.csv.gz"), index=False)
    acc, sens, text = summarize(df, cat)
    acc.to_csv(os.path.join(RESULTS, "access.csv"), index=False)
    sens.to_csv(os.path.join(RESULTS, "sensitivity.csv"), index=False)
    with open(os.path.join(RESULTS, "summary.txt"), "w") as fh:
        fh.write(text)
    print(text)
