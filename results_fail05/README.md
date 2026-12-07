# Failure-rate check: Matern-5/2 kernel, 5% failures

The main results (`results/`) assume 10% of experiments fail. None of the datasets record
failed runs, so that rate is an assumption. This folder reruns the active studies with 5%.
Everything else is the same: Matern-5/2 kernel, same seeds, code at commit 9fcfbb3.

**How it was made.** A copy of the repo with `TaskConfig.fail_prob = 0.05` (and the sweep's
default point moved to 0.05). The learned gates were retrained at 5%, since their training
campaigns use the default task settings. The studies then ran in the order of the main results:
gates, leaderboard, headline, KG, UCB–LCB, sweep, estimated model, online planning,
convergence, monotonicity, real noise, information audit, gate benchmark and diagnosis.
`paper_figures/` holds Antonio's figures regenerated from these results.

**Result: the conclusions do not change.** Headline agents, mean net utility over 4 datasets ×
250 seeds:

| Agent | 10% | 5% |
|---|---|---|
| Forward search, depth 2 | 0.300 | 0.304 |
| One-step VOI rule (ours) | 0.277 | 0.277 |
| Sparse sampling, depth 2 | 0.274 | 0.280 |
| MCTS | 0.259 | 0.269 |
| Pandora (Xie et al.) | 0.241 | 0.240 |
| Learned stopping gate | 0.222 | 0.249 |
| UCB–LCB, c = 4 | 0.213 | 0.219 |
| Knowledge gradient | 0.017 | 0.026 |
| GP-EI | 0.011 | 0.010 |

- Stopping gain (VOI rule − GP-EI): +0.266 at 10%, +0.267 at 5%.
- Picker effect (KG − EI): +0.006 at 10%, +0.016 at 5%. Not significant at either.
- No agent is significantly better than the VOI rule at either rate.
- One change: the learned gate is no longer significantly worse overall at 5% (Holm p 0.07).
  It still fails on Perovskite (−0.31 vs the VOI rule).

The full table is in `headline/summary.txt`.
