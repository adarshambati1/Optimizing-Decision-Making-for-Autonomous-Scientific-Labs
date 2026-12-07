"""The paper's headline table: 9 main agents + 1 appendix agent, paired tests against the one-step
rule, Holm-corrected.

    python experiments/headline.py          # reads results/leaderboard/campaigns.csv; no new runs

Agents are fixed in advance by role, not picked by score: one canonical configuration per
idea, the same configurations the other studies use (sweep, robustness, estimated model).

    never stops        ei (Liang et al.'s method)
    stopping rule      voi_rule (ours: one-step VOI under the task reward), pandora_stop (Xie et
                       al. 2025), ucb_lcb_4 (UCB-LCB regret bound, Makarova et al. 2022, threshold
                       chosen in hindsight). All pick with GP-EI; only the stopping test differs.
    planner            fs2 (forward search), bb2 (branch and bound), ss2 (sparse sampling), mcts
    learned            gate_hard_voi (the learned stopping gate)
    appendix           kg_stop_1 (cost-aware KG: KG picks and stops, exchange rate chosen in
                       hindsight). In the paper's appendix, not its main table.

The never-stopping KG picker is left out: the picker comparison uses the textbook pickers
(quantile, Thompson, UCB1, greedy; ADM ch. 15) instead: results_fail10/README.md.

Every agent is compared with voi_rule on the same 250 seeds x 4 datasets. Overall: the
per-seed mean over datasets (datasets weighted equally, as in the leaderboard), a paired
z-test, two-sided p, and Holm's correction across the 9 comparisons (8 main + the appendix agent). Per dataset:
the same test, Holm-corrected across all 36 agent x dataset comparisons. (DESPOT, sunsetted,
was a tenth agent in an earlier version; it tied the one-step rule, 0.276 vs 0.277.)

Writes results/headline/{table.csv, summary.txt}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from autolab.analysis.style import DS_LABEL
from autolab.paths import results

RESULTS = results("headline")
SOURCE = results("leaderboard") / "campaigns.csv"
REF = "voi_rule"
AGENTS = {  # agent -> (role, label)
    "ei": ("never stops", "GP-EI (Liang et al.)"),
    "voi_rule": ("stopping rule", "One-step VOI rule (ours)"),
    "pandora_stop": ("stopping rule", "Pandora's Box stopping (Xie et al.)"),
    "ucb_lcb_4": ("stopping rule", "UCB-LCB stopping (c in hindsight)"),
    "fs2": ("planner", "Forward search, depth 2"),
    "bb2": ("planner", "Branch and bound, depth 2"),
    "ss2": ("planner", "Sparse sampling, depth 2"),
    "mcts": ("planner", "MCTS, 200 simulations"),
    "gate_hard_voi": ("learned", "Learned stopping gate"),
    "kg_stop_1": ("appendix", "Cost-aware KG (lam tuned in hindsight)"),
}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def paired(x: pd.Series) -> tuple[float, float, float, float]:
    se = x.std(ddof=1) / np.sqrt(len(x))
    z = x.mean() / se if se > 0 else 0.0
    return x.mean(), se, z, 2 * norm.sf(abs(z))


def main():
    df = pd.read_csv(SOURCE)
    df = df[df.agent.isin(AGENTS)]
    missing = set(AGENTS) - set(df.agent)
    assert not missing, f"not in {SOURCE}: {sorted(missing)}"
    dss = [d for d in DS_LABEL if d in set(df.dataset)]
    piv = df.pivot_table(index=["dataset", "seed"], columns="agent", values="net_utility")
    assert piv.notna().all().all() and len(piv) == len(dss) * df.seed.nunique(), "unpaired campaigns"

    rows = []
    for a, (role, label) in AGENTS.items():
        g = df[df.agent == a]
        per_seed = g.groupby("seed").net_utility.mean()
        r = dict(agent=a, role=role, label=label, net_utility=per_seed.mean(),
                 se=per_seed.std(ddof=1) / np.sqrt(len(per_seed)),
                 hit_rate=g.hit_target.mean(), abandon_rate=1 - g.committed.mean(),
                 experiments=g.n_measure.mean(), sec_per_decision=g.sec_per_decision.mean())
        for ds in dss:
            r[ds] = g[g.dataset == ds].net_utility.mean()
        if a != REF:
            d = (piv[a] - piv[REF]).groupby(level="seed").mean()
            r["diff_vs_ref"], r["diff_se"], r["z"], r["p"] = paired(d)
            for ds in dss:
                r[f"{ds}_diff"], _, r[f"{ds}_z"], r[f"{ds}_p"] = paired(piv.loc[ds, a] - piv.loc[ds, REF])
        rows.append(r)
    t = pd.DataFrame(rows).set_index("agent")
    cmp = t.index != REF
    t.loc[cmp, "p_holm"] = holm(t.loc[cmp, "p"].to_numpy())
    flat = [(a, ds) for a in t.index[cmp] for ds in dss]
    adj = holm(np.array([t.loc[a, f"{ds}_p"] for a, ds in flat]))
    for (a, ds), q in zip(flat, adj):
        t.loc[a, f"{ds}_p_holm"] = q
    t = t.sort_values("net_utility", ascending=False)
    cmp = t.index != REF
    t.to_csv(RESULTS / "table.csv")

    def sig(p):
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."

    lines = [f"Headline agents, default settings, {df.seed.nunique()} paired seeds x {len(dss)} datasets "
             f"(from {SOURCE.relative_to(SOURCE.parents[2])}).",
             f"Differences are agent - {REF}; p two-sided, Holm-corrected over the {cmp.sum()} overall "
             f"comparisons (per-dataset columns: over all {len(flat)}).\n"]
    hdr = (f"{'agent':38s} {'role':18s} {'net':>6s} {'±se':>6s}  {'vs one-step':>12s} {'Holm p':>10s}  "
           + "  ".join(f"{DS_LABEL[d][:10]:>14s}" for d in dss) + f"  {'exps':>5s} {'s/dec':>6s}")
    lines += [hdr, "-" * len(hdr)]
    for a, r in t.iterrows():
        if a == REF:
            vs, ph = f"{'(reference)':>12s}", f"{'':>8s}"
            per = "  ".join(f"{r[d]:>14.3f}" for d in dss)
        else:
            vs = f"{r.diff_vs_ref:+.3f} ({r.z:+.1f})"
            ph = f"{('<.001' if r.p_holm < 0.001 else f'{r.p_holm:.3f}')} {sig(r.p_holm):>4s}"
            per = "  ".join(f"{r[d]:>6.3f} {r[f'{d}_diff']:+.2f}{'*' if r[f'{d}_p_holm'] < 0.05 else ' '}"
                            for d in dss)
        lines.append(f"{r.label:38s} {r.role:18s} {r.net_utility:6.3f} {r.se:6.3f}  {vs:>12s} {ph}  {per}  "
                     f"{r.experiments:5.1f} {r.sec_per_decision:6.3f}")
    lines.append("\nPer-dataset cells: mean net utility, then the difference vs the one-step rule (* = Holm p < 0.05).")
    lines.append("Stars in 'Holm p': * < 0.05, ** < 0.01, *** < 0.001, n.s. = not significant.")
    ties = [AGENTS[a][1] for a in t.index[cmp] if t.loc[a, "p_holm"] >= 0.05]
    worse = [AGENTS[a][1] for a in t.index[cmp] if t.loc[a, "p_holm"] < 0.05 and t.loc[a, "diff_vs_ref"] < 0]
    better = [AGENTS[a][1] for a in t.index[cmp] if t.loc[a, "p_holm"] < 0.05 and t.loc[a, "diff_vs_ref"] > 0]
    lines += ["", f"Not significantly different from the one-step rule: {', '.join(ties) or 'none'}.",
              f"Significantly worse: {', '.join(worse) or 'none'}.",
              f"Significantly better: {', '.join(better) or 'none'}."]
    text = "\n".join(lines) + "\n"
    (RESULTS / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
