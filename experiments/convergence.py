"""How fast does each agent reach a top-5% material when experiments are free?

    python experiments/convergence.py                 # 100 seeds per dataset
    python experiments/convergence.py --seeds 5       # quick smoke run

No-cost condition (as experiments/no_cost.py): cost 1e-9, still capped at 50 experiments,
so stopping is worthless and only the choice of experiments matters. At every decision the
agent's state is logged, and two "time to top 5%" measures are computed per campaign:

    found       experiments run until the first successful reading of a top-5% candidate
    identified  experiments run until the agent's best guess (the candidate it would commit
                to now) is a top-5% candidate and stays one for the rest of the campaign

A campaign that never gets there (or stops first) counts as 51 (censored) for the mean,
and the curves report the share of campaigns that got there within t experiments.

Writes results/convergence/{campaigns.csv, curves.csv, summary.txt, figures/convergence.png}.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from autolab.agents.baselines import Policy, terminal_action  # noqa: E402
from autolab.agents.catalogue import catalogue  # noqa: E402
from autolab.paths import results  # noqa: E402
from autolab.sim.datasets import DATASETS, load_pool  # noqa: E402
from autolab.sim.pomdp import TaskConfig  # noqa: E402
from autolab.sim.runner import run_episode  # noqa: E402

RESULTS = results("convergence")
CAP, FREE = 50, 1e-9
CFG = TaskConfig(cost=FREE, budget=CAP * FREE)
CENSOR = CAP + 1
# ds3 (DESPOT) and learned_batch_q (offline RL) were sunsetted; results/convergence/ still has their rows
AGENTS = ["ei", "mcts", "voi_rule", "pandora_stop", "fs2", "ss2", "never_thompson", "never_ucb1",
          "never_greedy", "never_quantile", "gate_hard_voi"]


class Tracker(Policy):
    """Wraps an agent; at every decision logs (experiments so far, found a top-5%?, best guess)."""

    def __init__(self, inner, good):
        self.inner, self.good, self.log = inner, good, []
        self.name = getattr(inner, "name", "agent")

    def reset(self, rng):
        self.inner.reset(rng)

    def act(self, state):
        found = any(self.good[k] for k, _ in state.obs)
        a = terminal_action(state)
        guess_good = a[0] == "commit" and bool(self.good[a[1]])
        self.log.append((state.n_attempts, found, guess_good))
        return self.inner.act(state)


def first_found(log):
    for n, found, _ in log:
        if found:
            return n
    return CENSOR


def first_identified(log):
    """First step after which the best guess is top 5% at every later decision."""
    t = CENSOR
    for n, _, good in reversed(log):
        if not good:
            break
        t = n
    return t


_POOLS, _CAT = {}, None


def job(args):
    global _CAT
    agent, ds, seed = args
    if _CAT is None:
        _CAT = catalogue()
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    pool = _POOLS[ds]
    good = pool.f >= pool.quantile(CFG.tau_quantile)
    tr = Tracker(_CAT[agent].build(ds), good)
    r = run_episode(pool, CFG, tr, seed)
    return dict(agent=agent, dataset=ds, seed=seed, found=first_found(tr.log),
                identified=first_identified(tr.log), n_measure=r["n_measure"], hit_target=r["hit_target"],
                net_utility=r["net_utility"])


def curves(df):
    rows = []
    for (a, ds), g in df.groupby(["agent", "dataset"]):
        for t in range(1, CAP + 1):
            rows.append(dict(agent=a, dataset=ds, t=t, found=(g.found <= t).mean(),
                             identified=(g.identified <= t).mean()))
    return pd.DataFrame(rows)


def summarize(df) -> str:
    dss = [d for d in DATASETS if d in set(df.dataset)]
    out = [f"Time to a top-5% material with free experiments (cap {CAP}); {df.seed.nunique()} seeds per "
           f"dataset. Mean experiments (never reached = {CENSOR}); lower is faster.\n"]
    for metric in ("found", "identified"):
        m = df.groupby(["agent", "dataset"])[metric].mean().unstack()[dss]
        m["mean"] = m.mean(1)
        for t in (10, 20):
            m[f"share<={t}"] = df.assign(ok=df[metric] <= t).groupby("agent").ok.mean()
        m = m.sort_values("mean")
        m.insert(0, "rank", range(1, len(m) + 1))
        # paired comparison against GP-EI (same seeds)
        piv = df.pivot_table(index=["dataset", "seed"], columns="agent", values=metric)
        d = piv.sub(piv["ei"], axis=0).groupby(level="seed").mean()
        m["vs_ei"] = d.mean()
        m["z_vs_ei"] = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        out.append(f"--- {metric} ---\n" + m.to_string(float_format=lambda v: f"{v:.2f}") + "\n")
    return "\n".join(out)


def figure(cv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from autolab.analysis.style import DS_LABEL, INK, apply_style
    apply_style()
    color = {"ei": "#2a78d6", "mcts": "#eb6834", "voi_rule": "#1baf7a", "pandora_stop": "#c2185b",
             "fs2": "#eda100", "ss2": "#e87ba4", "ds3": "#8a5a2b", "gate_hard_voi": "#6250d6",
             "learned_batch_q": "#8c8c8c"}
    dss = [d for d in DS_LABEL if d in set(cv.dataset)]
    fig, axes = plt.subplots(2, len(dss), figsize=(3.6 * len(dss), 6.4), sharex=True, sharey=True)
    for i, metric in enumerate(("found", "identified")):
        for j, ds in enumerate(dss):
            ax = axes[i, j]
            for a, g in cv[cv.dataset == ds].groupby("agent"):
                if a.startswith("never_"):
                    ax.plot(g.t, g[metric], color="#bdbdbd", lw=0.8, zorder=1)
                else:
                    ax.plot(g.t, g[metric], color=color.get(a, "#444"), lw=1.6, label=a, zorder=2)
            if i == 0:
                ax.set_title(DS_LABEL[ds], color=INK)
            if j == 0:
                ax.set_ylabel({"found": "Share that has measured\na top-5% material",
                               "identified": "Share whose best guess is\nnow a top-5% material"}[metric])
            if i == 1:
                ax.set_xlabel("Experiments run")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], color="#bdbdbd")], lab + ["other pickers (never stop)"],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("How fast each agent reaches a top-5% material when experiments are free", color=INK)
    fig.tight_layout()
    (RESULTS / "figures").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "figures" / "convergence.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    a = ap.parse_args()
    jobs = [(ag, ds, s) for ag in a.agents for ds in a.datasets for s in range(a.seeds)]
    jobs.sort(key=lambda j: j[0] not in ("mcts", "ss2"))
    with mp.Pool(os.cpu_count()) as pool:
        rows = list(pool.imap_unordered(job, jobs, chunksize=2))
    df = pd.DataFrame(rows).sort_values(["agent", "dataset", "seed"])
    df.to_csv(RESULTS / "campaigns.csv", index=False)
    cv = curves(df)
    cv.to_csv(RESULTS / "curves.csv", index=False)
    text = summarize(df)
    (RESULTS / "summary.txt").write_text(text)
    figure(cv)
    print(text)


if __name__ == "__main__":
    main()
