# Headline table for the paper

The leaderboard ranks its agents. The paper's main table uses 10, **fixed in advance by role,
not picked by score**: one canonical configuration per idea, the same ones the other studies
use. Every agent is compared with the one-step VOI rule on the same 250 seeds × 4 datasets,
and p-values are Holm-corrected for multiple comparisons.

Code: `experiments/headline.py` (table, no new runs: reads `results/leaderboard/campaigns.csv`),
`experiments/plots/headline.py` (figure). Results: `results/headline/`.

| Agent | Role | Net utility | vs one-step rule (z) | Holm p | Experiments | ms / decision |
|---|---|---|---|---|---|---|
| Forward search, depth 2 | planner | 0.300 | +0.022 (+1.3) | n.s. | 13.0 | 10 |
| **One-step VOI rule (ours)** | one-step stopping | **0.277** | reference | | 13.0 | 5 |
| Sparse sampling, depth 2 | planner | 0.274 | −0.003 (−0.2) | n.s. | 18.5 | 22 |
| Cost-aware KG (rate tuned in hindsight) | one-step stopping | 0.269 | −0.009 (−0.5) | n.s. | 16.1 | 23 |
| MCTS, 200 simulations | planner | 0.259 | −0.018 (−1.1) | n.s. | 15.2 | 56 |
| Pandora's Box stopping (Xie et al.) | one-step stopping | 0.241 | −0.037 (−2.9) | 0.019 | 22.9 | 5 |
| Learned stopping gate | learned | 0.222 | −0.055 (−4.9) | < 0.001 | 25.5 | 3 |
| UCB–LCB regret stopping (Makarova et al.; threshold tuned in hindsight) | one-step stopping | 0.213 | −0.064 (−4.8) | < 0.001 | 10.2 | 4 |
| Knowledge gradient (never stops) | never stops | 0.017 | −0.260 (−16.0) | < 0.001 | 50 | 24 |
| GP-EI (Liang et al.; never stops) | never stops | 0.011 | −0.266 (−17.1) | < 0.001 | 50 | 5 |

Standard errors ≈ 0.013. Per-dataset values and Holm-corrected per-dataset tests (36
comparisons): `results/headline/summary.txt`.

## What the table says

1. **Nothing beats the one-step rule after correction.** The three planners and tuned
   cost-aware KG are statistically tied with it. Forward search's lead (+0.022) is not
   significant.
2. **The one-step rule is the cheapest agent in the tie:** about 5 ms per decision, against
   10–56 ms for the planners.
3. **Everything significantly worse either never stops or stops badly.** Never-stopping
   GP-EI and KG lose about 0.26. Pandora loses 0.04 because it ignores reading noise.
   UCB–LCB loses 0.06: it stops once the best candidate is pinned down, whatever that costs
   or pays. It stops too early on Crossed barrel (−0.16) and needs its threshold tuned in
   hindsight to do even this well. The
   learned gate loses 0.06 overall, but it is not uniformly worse: it wins on Crossed barrel
   and AgNP (+0.08, +0.11) and loses heavily on Perovskite (−0.33), where it fails to give up.
4. **Per dataset, the one-step rule's weak spot is AgNP.** The planners score 0.05–0.07
   higher there and the gate 0.11; after correction only the gate's lead is significant.
   This matches the monotonicity study, where the one-step rule stops too early on AgNP.

Figure: `results/headline/figures/score_vs_compute.png`.

DESPOT (depth 3) was a tenth row before it was sunsetted. It tied the one-step rule
(0.276 vs 0.277, z −0.1); one appendix sentence covers it.

Caveat: compute is wall-clock time per decision, measured during the leaderboard run on
one machine. Use it as a relative scale, not an absolute cost.
