"""Figures for the parameter sweep: results/sweep/figures/

    python experiments/plots/sweep.py

    info_matrix.png      which agent reads which setting (from the information audit)
    sweep.png            one panel per setting, averaged over datasets: net utility minus
                         GP-EI's (paired by seed, +-1 SE); strip on top = winner at each value
    sweep_by_dataset.png the same, one row per setting and one column per dataset
    winner_map.png       winner at every setting value x dataset, labeled with its margin
    live_vs_frozen.png   net utility of agents that plan with the told values vs agents
                         fitted at the defaults (group means, +-1 SE), with GP-EI for scale

Line style comes from the audit: solid = the agent's own logic reads that setting,
dotted = it ignores it, dashed = fitted at the default settings and not refit (frozen).
A faded winner cell means the win over the runner-up is not significant (|z| < 2).
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from autolab.analysis.style import DS_LABEL, INK, MUTED, apply_style  # noqa: E402
from autolab.paths import reference, results  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sweep import tier  # noqa: E402  (experiments/sweep.py)

RESULTS = results("sweep")
FIG = RESULTS / "figures"
os.makedirs(FIG, exist_ok=True)

AGENTS = ["ei", "mcts", "voi_rule", "pandora_stop", "fs2", "ss2", "gate_hard_voi", "gate_hard"]
# The learned stoppers (learned_bc_mcts, learned_batch_q) are sunsetted: their rows stay in sweep.csv
# but are left out of every figure, winner map included.
COLOR = {"ei": "#2a78d6", "mcts": "#eb6834", "voi_rule": "#1baf7a", "pandora_stop": "#c2185b", "fs2": "#eda100",
         "ss2": "#e87ba4", "gate_hard_voi": "#6250d6", "gate_hard": "#008300",
         "learned_bc_mcts": "#8a5a2b", "learned_batch_q": "#8c8c8c", "tie": "#d6d5d0"}
LABEL = {"ei": "GP-EI baseline", "mcts": "MCTS", "voi_rule": "One-step VOI rule",
         "pandora_stop": "Pandora's Box stopping (Xie et al.)",
         "fs2": "Forward search (d=2)", "ss2": "Sparse sampling (d=2)",
         "gate_hard_voi": "Learned gate (+VOI input)", "gate_hard": "Learned gate (no cost input)",
         "learned_bc_mcts": "Learned stopper (BC of MCTS)", "learned_batch_q": "Learned stopper (batch Q)",
         "tie": "Tie (top agents identical)"}
SETTINGS = ["cost", "max_experiments", "commit_cost", "tau_quantile", "noise_scale", "fail_prob",
            "outlier_prob", "n_init"]
TITLE = {"cost": "Cost per experiment", "max_experiments": "Experiment cap",
         "commit_cost": "Commit (scale-up) cost", "tau_quantile": "Spec: pool quantile",
         "noise_scale": "Reading noise (× replicate sd)", "fail_prob": "Failure rate",
         "outlier_prob": "Outlier rate", "n_init": "Initial random experiments"}
DEFAULTS = {"cost": 0.01, "max_experiments": 50, "commit_cost": 0.1, "tau_quantile": 0.95,
            "noise_scale": 1.0, "fail_prob": 0.1, "outlier_prob": 0.05, "n_init": 3}
STYLE = {"reads": "-", "belief": "-", "ignores": ":", "frozen": "--"}
TIER_TEXT = {"reads": "reads it", "ignores": "ignores it", "frozen": "fitted at default",
             "belief": "via belief only", "frozen_reads": "reads it,\nfitted at default",
             "frozen_ignores": "ignores it,\nfitted at default",
             "frozen_belief": "via belief,\nfitted at default"}


def style(t):
    return STYLE["frozen" if t.startswith("frozen") else t]
apply_style()


def rel_to_ei(df, by):
    """Per (by..., agent): mean of (net utility - GP-EI's net utility on the same seed), its SE.
    Seeds are paired; when datasets are pooled, each seed's difference is averaged over datasets."""
    key = ["setting", "value", "dataset", "seed"]
    ei = df[df.agent == "ei"].set_index(key)["net_utility"]
    d = df.set_index(key)
    d = d.assign(diff=d["net_utility"] - ei.reindex(d.index).to_numpy()).reset_index()
    per_seed = d.groupby(by + ["agent", "seed"])["diff"].mean()
    g = per_seed.groupby(by + ["agent"])
    return pd.DataFrame({"mean": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.size())}).reset_index()


def winners(df, by):
    """Per by-group: best agent by mean net utility, margin over runner-up, paired z."""
    rows = []
    pooled = df.groupby(by + ["agent", "seed"])["net_utility"].mean().reset_index()
    for k, g in pooled.groupby(by):
        piv = g.pivot(index="seed", columns="agent", values="net_utility")
        m = piv.mean().sort_values(ascending=False)
        a, b = m.index[0], m.index[1]
        d = piv[a] - piv[b]
        sd = d.std(ddof=1)
        tie = abs(m[a] - m[b]) < 1e-9
        n_tied = 1                                   # agents not significantly below the best
        for c in m.index[1:]:
            dc = piv[a] - piv[c]
            sdc = dc.std(ddof=1)
            if sdc == 0 or dc.mean() / (sdc / np.sqrt(len(dc))) < 2:
                n_tied += 1
        z = d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else (0.0 if tie else np.inf)
        rows.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), winner="tie" if tie else a, runner_up=b,
                         best=m[a], margin=m[a] - m[b], z=z, n_tied=n_tied))
    return pd.DataFrame(rows)


def panel(ax, df_rel, win, tiers, setting, show_ylabel):
    vals = sorted(df_rel[df_rel.setting == setting].value.unique())
    x = np.arange(len(vals))
    for a in AGENTS:
        s = df_rel[(df_rel.setting == setting) & (df_rel.agent == a)].set_index("value").reindex(vals)
        if s["mean"].isna().all():
            continue
        ls = style(tiers.get((a, setting), "reads"))
        lw = 2.0 if a in ("ei", "mcts", "voi_rule") else 1.3
        ax.plot(x, s["mean"], ls, color=COLOR[a], lw=lw, marker="o", ms=2.5, zorder=3)
        ax.fill_between(x, s["mean"] - s["se"], s["mean"] + s["se"], color=COLOR[a], alpha=0.10, lw=0)
    if DEFAULTS[setting] in vals:
        ax.axvline(vals.index(DEFAULTS[setting]), color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.set_xticks(x, [f"{v:g}" for v in vals])
    ax.set_xlim(-0.5, len(vals) - 0.5)
    if show_ylabel:
        ax.set_ylabel("Net utility − GP-EI")
    # winner strip
    w = win[win.setting == setting].set_index("value").reindex(vals)
    top = ax.inset_axes([0, 1.02, 1, 0.07])
    for i, (_, r) in enumerate(w.iterrows()):
        sig = abs(r.z) >= 2
        top.add_patch(plt.Rectangle((i - 0.5, 0), 1, 1, color=COLOR[r.winner], alpha=1 if sig else 0.3,
                                    lw=0))
    top.set_xlim(-0.5, len(vals) - 0.5)
    top.set_ylim(0, 1)
    top.axis("off")


def legend_handles():
    hs = [Line2D([], [], color=COLOR[a], lw=2, label=LABEL[a]) for a in AGENTS]
    hs += [Line2D([], [], color=INK, ls=STYLE[t], lw=1.3, label=f"line: {TIER_TEXT[t]}")
           for t in ("reads", "ignores", "frozen")]
    hs += [Patch(color=MUTED, alpha=1, label="strip: winner (|z| ≥ 2)"),
           Patch(color=MUTED, alpha=0.3, label="strip: winner, not significant")]
    return hs


def fig_sweep(df, tiers):
    rel = rel_to_ei(df, ["setting", "value"])
    win = winners(df, ["setting", "value"])
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for i, (ax, s) in enumerate(zip(axes.flat, SETTINGS)):
        panel(ax, rel, win, tiers, s, i % 4 == 0)
        ax.set_title(TITLE[s], color=INK, fontsize=10, pad=16)
    n = df.seed.nunique()
    fig.suptitle(f"Which agent wins as each setting moves (others at default; mean of {df.dataset.nunique()} "
                 f"datasets, {n} paired seeds, ±1 SE)", fontsize=11, color=INK, y=1.0)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(FIG / "sweep.png")
    plt.close(fig)


def fig_by_dataset(df, tiers):
    rel = rel_to_ei(df, ["setting", "value", "dataset"])
    win = winners(df, ["setting", "value", "dataset"])
    dss = [d for d in DS_LABEL if d in set(df.dataset)]
    fig, axes = plt.subplots(len(SETTINGS), len(dss), figsize=(3.4 * len(dss), 2.3 * len(SETTINGS)),
                             squeeze=False)
    for i, s in enumerate(SETTINGS):
        for j, ds in enumerate(dss):
            ax = axes[i, j]
            panel(ax, rel[rel.dataset == ds], win[win.dataset == ds], tiers, s, j == 0)
            if i == 0:
                ax.set_title(DS_LABEL[ds], color=INK, fontsize=11, pad=18)
            if j == 0:
                ax.set_ylabel(f"{TITLE[s]}\nNet utility − GP-EI", fontsize=8.5)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.025))
    fig.tight_layout()
    fig.savefig(FIG / "sweep_by_dataset.png")
    plt.close(fig)


def fig_winner_map(df):
    dss = [d for d in DS_LABEL if d in set(df.dataset)]
    w_ds = winners(df, ["setting", "value", "dataset"])
    w_all = winners(df, ["setting", "value"]).assign(dataset="mean")
    w = pd.concat([w_ds, w_all])
    cols = dss + ["mean"]
    rows = [(s, v) for s in SETTINGS for v in sorted(df[df.setting == s].value.unique())]
    fig, ax = plt.subplots(figsize=(1.9 * len(cols) + 3.2, 0.27 * len(rows) + 1.4))
    wi = w.set_index(["setting", "value", "dataset"])
    for i, (s, v) in enumerate(rows):
        for j, c in enumerate(cols):
            r = wi.loc[(s, v, c)]
            sig = abs(r.z) >= 2
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=COLOR[r.winner], alpha=0.9 if sig else 0.3,
                                       lw=0.5, ec="white"))
            txt = "tie" if r.winner == "tie" else f"+{r.margin:.2f}"
            if r.n_tied > 1:
                txt += f"  ({r.n_tied} tied)"
            ax.text(j + 0.5, i + 0.5, txt, ha="center",
                    va="center", fontsize=7, color="white" if sig else INK)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5, [DS_LABEL.get(c, "Mean of datasets") for c in cols])
    ax.xaxis.tick_top()
    labels = [f"{TITLE[s]} = {v:g}" + ("  (default)" if v == DEFAULTS[s] else "") for s, v in rows]
    ax.set_yticks(np.arange(len(rows)) + 0.5, labels, fontsize=7.5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    edges = np.cumsum([sum(1 for r in rows if r[0] == s) for s in SETTINGS])[:-1]
    for e in edges:
        ax.axhline(e, color=INK, lw=1)
    present = [a for a in AGENTS + ["tie"] if a in set(w.winner)]
    ax.legend(handles=[Patch(color=COLOR[a], label=LABEL[a]) for a in present]
              + [Patch(color=MUTED, alpha=0.3, label="faded: |z| < 2 vs runner-up")],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
    ax.set_title("Winner at each setting (cell text: margin over runner-up in net utility;\n"
                 "'k tied' = agents, winner included, not significantly below the winner at |z| < 2)",
                 color=INK, fontsize=10, pad=28)
    fig.savefig(FIG / "winner_map.png")
    plt.close(fig)


LIVE = ["mcts", "voi_rule", "fs2", "ss2"]       # pandora_stop is shown on its own, not in the group
FROZEN = ["gate_hard_voi", "gate_hard"]


def fig_live_vs_frozen(df):
    grp = {"Plans with the told values (MCTS, one-step, FS, SS)": (LIVE, "#eb6834", "-"),
           "Fitted at defaults (2 learned gates)": (FROZEN, "#6250d6", "--"),
           "GP-EI baseline (no stopping)": (["ei"], "#2a78d6", ":")}
    per_seed = df.groupby(["setting", "value", "agent", "seed"]).net_utility.mean().reset_index()
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6))
    for ax, s in zip(axes.flat, SETTINGS):
        d = per_seed[per_seed.setting == s]
        vals = sorted(d.value.unique())
        x = np.arange(len(vals))
        for label, (agents, c, ls) in grp.items():
            g = d[d.agent.isin(agents)].groupby(["value", "seed"]).net_utility.mean().groupby("value")
            m, se = g.mean().reindex(vals), (g.std(ddof=1) / np.sqrt(g.size())).reindex(vals)
            ax.plot(x, m, ls, color=c, lw=2, marker="o", ms=3, label=label)
            ax.fill_between(x, m - se, m + se, color=c, alpha=0.12, lw=0)
        ax.axvline(vals.index(DEFAULTS[s]), color=MUTED, lw=0.8, ls=(0, (2, 2)))
        ax.set_xticks(x, [f"{v:g}" for v in vals])
        ax.set_title(TITLE[s], color=INK, fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Net utility")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Agents fitted at the default settings fall further behind as conditions get harder "
                 "(dotted vertical line = default)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "live_vs_frozen.png")
    plt.close(fig)


def fig_info_matrix(tiers):
    shade = {"reads": "#1baf7a", "ignores": "#e4e3df", "belief": "#9fc9f0", "frozen_reads": "#eda100",
             "frozen_ignores": "#f6d9a0", "frozen_belief": "#f6d9a0"}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, a in enumerate(AGENTS):
        for j, s in enumerate(SETTINGS):
            t = tiers.get((a, s))
            if t is None:
                continue
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=shade[t], ec="white", lw=1.5))
            ax.text(j + 0.5, i + 0.5, TIER_TEXT[t], ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xlim(0, len(SETTINGS))
    ax.set_ylim(len(AGENTS), 0)
    ax.set_xticks(np.arange(len(SETTINGS)) + 0.5, [TITLE[s] for s in SETTINGS], rotation=25, ha="left",
                  fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(AGENTS)) + 0.5, [LABEL[a] for a in AGENTS], fontsize=8.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Information audit: does the agent's own logic use each setting?", color=INK,
                 fontsize=10, pad=10)
    fig.savefig(FIG / "info_matrix.png")
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv(RESULTS / "sweep.csv")
    df = df[df.agent.isin(AGENTS)]
    access = pd.read_csv(reference("information_audit", "access.csv")).set_index("agent")
    tiers = {(a, s): tier(a, s, access) for a in AGENTS for s in SETTINGS if a in set(df.agent)}
    fig_info_matrix(tiers)
    fig_sweep(df, tiers)
    fig_by_dataset(df, tiers)
    fig_winner_map(df)
    fig_live_vs_frozen(df)
    print(f"wrote {FIG}")
