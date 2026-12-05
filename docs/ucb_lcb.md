# Regret-bound (UCB–LCB) stopping

**Question.** The standard non-cost-aware way to stop BO is to stop once the best tested
candidate is provably close to the true best (Makarova et al., ICLR 2022). Does that rule do as
well as the one-step VOI rule, which stops on the lab's own cost and payoff?

**Agent.** `ucb_lcb_<c>` (`src/autolab/agents/ucb_lcb.py`):
- GP-EI picks experiments, as `voi_rule` and `pandora_stop` do, so only the stopping rule differs.
- It stops when `max_k UCB_k − max_{tested k} LCB_k ≤ c × reading-noise sd`, with
  UCB/LCB = μ ± 2σ.
- Makarova et al. set the threshold to the noise level (c = 1).
- The task gives no c, so we ran c = 1, 2, 4, 6, 8 and report the best **in hindsight**. That
  is an optimistic view of the rule.

**Run.** `python experiments/ucb_lcb.py`: 250 paired seeds × 4 datasets at default settings.
It takes about a minute. Results are in `results/ucb_lcb/`.

| Agent | P3HT/CNT | Perovskite | Crossed barrel | AgNP | Mean | Experiments |
|---|---|---|---|---|---|---|
| One-step VOI rule | 0.385 | −0.058 | 0.295 | 0.487 | **0.277** | 13.0 |
| Pandora (Xie et al.) | 0.307 | −0.115 | 0.314 | 0.457 | 0.241 | 22.9 |
| UCB–LCB, c = 4 (best in hindsight) | 0.319 | −0.033 | 0.132 | 0.434 | 0.213 | 10.2 |
| UCB–LCB, c = 6 | 0.291 | −0.019 | 0.048 | 0.334 | 0.164 | 5.8 |
| UCB–LCB, c = 8 | 0.345 | −0.018 | 0.037 | 0.171 | 0.134 | 4.1 |
| UCB–LCB, c = 2 | 0.044 | −0.175 | 0.171 | 0.298 | 0.084 | 39.4 |
| UCB–LCB, c = 1 (paper's default) | −0.006 | −0.442 | 0.213 | 0.296 | 0.015 | 49.8 |
| GP-EI (never stops) | −0.006 | −0.450 | 0.213 | 0.296 | 0.013 | 50.0 |

Paired differences (z):
- One-step rule − UCB–LCB at c = 4: **+0.064 (z +4.8)**. In the headline table, with Holm
  correction across 9 comparisons, p < 0.001.
- One-step rule − UCB–LCB at c = 1: +0.262 (z +16.9).
- Pandora − UCB–LCB at c = 4: +0.028 (z +1.9).

## What it says

1. **At its published default the rule almost never stops.** With noisy readings, the bound
   can't shrink below a few noise standard deviations: it bottoms out at 3–4× the noise sd.
   So c = 1 behaves like never stopping, at 0.015 vs GP-EI's 0.013.
2. **Tuned in hindsight, it is still significantly worse than the one-step rule.** It also does
   worse than Pandora (−0.028, z −1.9, not significant).
3. **The best threshold does not transfer between datasets.** In hindsight it is c = 8 on
   P3HT/CNT and Perovskite, c = 1 on Crossed barrel, and c = 4 on AgNP. Crossed barrel needs
   many experiments, so any threshold large enough to stop elsewhere stops too early there.
4. **Why it loses.** The rule asks "is the optimum found to tolerance?" and ignores what an
   experiment costs and what committing pays. Most of the loss comes from Crossed barrel:
   - UCB–LCB at c = 4 stops after 6.5 experiments, against the one-step rule's 16.8.
   - The chance its committed candidate meets spec halves, from 0.56 to 0.28.

   On Perovskite, where almost nothing meets spec, stopping early helps it slightly
   (−0.033 vs −0.058).

`ucb_lcb_4` is in the leaderboard and the headline table (`docs/headline.md`).
