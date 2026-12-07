# Rerun on today's code: Matern-5/2 kernel, 10% failures

The same settings as `results/` (Matern-5/2, 10% failures, same seeds), rerun with the code at
commit 9fcfbb3. `results/` was kept as it was: it predates three code fixes (README, "Results
status"). This folder is the consistent set to use for the paper.

**How it was made.** A copy of the repo at 9fcfbb3, so `results/` could not be touched. Gates
retrained; then the leaderboard, headline, KG, UCB–LCB, sweep, estimated model, online planning,
convergence, monotonicity, real noise, information audit, gate benchmark and diagnosis.
`paper_figures/` holds Antonio's figures regenerated from these results, with the paper's
main-table agents (see `experiments/headline.py`).

**Result: the code fixes change nothing that matters.** 98.5% of all leaderboard campaigns are
identical to `results/`. Headline agents, mean net utility (4 datasets × 250 seeds):

| Agent | results/ (old code) | this folder |
|---|---|---|
| Forward search, depth 2 | 0.300 | 0.298 |
| Branch and bound, depth 2 | 0.298 | 0.298 |
| One-step VOI rule (ours) | 0.277 | 0.277 |
| Sparse sampling, depth 2 | 0.274 | 0.274 |
| Cost-aware KG (appendix) | 0.268 | 0.268 |
| MCTS | 0.259 | 0.262 |
| Pandora (Xie et al.) | 0.241 | 0.241 |
| Learned stopping gate | 0.222 | 0.233 |
| UCB–LCB, c = 4 | 0.213 | 0.213 |
| GP-EI | 0.011 | 0.013 |

The learned gate moved most (+0.011): its weights were retrained. It is still significantly
worse than the one-step rule (−0.045, Holm p 0.001) and still fails on Perovskite.

Main table and appendix split: `headline/summary.txt`. Pickers × stopping: below.

## Does the picker matter? Pickers × stopping

**Question.** Our claim is that when to stop matters far more than which experiment to run.
Does adding the one-step VOI stopping rule help whatever picks the experiments, and does the
choice of picker matter once stopping is handled?

**Agents.** Five pickers, each run two ways: never stopping (spends the 50-experiment cap)
and stopped by the one-step VOI rule. Four pickers come from the course textbook (*Algorithms
for Decision Making*, ch. 15), adapted from bandits to the GP belief:
- **Quantile exploration** (ADM 15.4): the candidate with the highest upper quantile (95%).
- **Posterior (Thompson) sampling** (ADM 15.4): draw one plausible objective from the GP
  belief and test its best untested candidate.
- **UCB1** (ADM 15.4): predicted score plus an uncertainty bonus (c = 1, not tuned).
- **Greedy** (ADM 15.3's baseline): always the highest predicted score; no exploration.

Code: `src/autolab/agents/exploration.py`. Data: `leaderboard/campaigns.csv` in this folder, 4 datasets × 250 paired seeds. No extra runs.

| Picker | Source | Never stops | VOI rule stops | Stopping gain (z) | vs EI, both VOI-stopped (z) |
|---|---|---|---|---|---|
| GP-EI (Liang et al.) | — | 0.013 | 0.277 | +0.264 (+17.1) | — |
| Quantile exploration | ADM 15.4 | -0.009 | 0.260 | +0.269 (+17.0) | -0.017 (-1.0) |
| Posterior (Thompson) sampling | ADM 15.4 | -0.026 | 0.253 | +0.279 (+23.1) | -0.024 (-1.4) |
| UCB1 | ADM 15.4 | -0.032 | 0.187 | +0.219 (+16.3) | -0.090 (-5.2) |
| Greedy (no exploration) | ADM 15.3 | -0.040 | 0.164 | +0.203 (+15.9) | -0.114 (-6.5) |

### What it says

1. **Stopping helps every picker**, by +0.20 to +0.28 (all z ≥ 15.9).
2. **Among reasonable pickers, the choice barely matters.** With VOI stopping, quantile
   (−0.017) and Thompson (−0.024) are not significantly different from GP-EI. The gap is about
   a tenth of the stopping gain.
3. **Bad pickers do hurt.** Greedy never explores (−0.114) and UCB1's bonus is untuned
   (−0.090). Stopping still adds over +0.20 to both.

This replaces the never-stopping knowledge-gradient picker as the picker comparison. (KG
gave the same answer: KG − EI = +0.006 never stopping, −0.005 with VOI stopping.)
