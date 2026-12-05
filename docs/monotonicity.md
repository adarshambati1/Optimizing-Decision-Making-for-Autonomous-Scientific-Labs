# Is the stopping problem monotone?

**Question.** The one-step value-of-information rule ties every deeper planner on average.
Classic optimal-stopping theory (Chow, Robbins & Siegmund) says a one-step look-ahead rule
is *optimal* when the problem is **monotone**: once one more experiment is not worth its
cost, it never becomes worth it again. Is our environment monotone, and is that why the
one-step rule works?

**Answer.** No. About two thirds of campaigns become "worth continuing" again after the
one-step rule first says stop. Whether that matters depends on the dataset: on AgNP the
rule stops too early, on P3HT and Perovskite stopping at the first stop is right.

Code: `experiments/monotonicity.py`. Results: `results/monotonicity/` (`steps.csv`,
`campaigns.csv`, `summary.txt`). Default settings, 100 seeds per dataset, 400 campaigns.

## How it was checked

GP-EI is run to the full 50-experiment budget. Its picks are exactly the experiments the
one-step rule would choose if it kept going (same seeds), so each campaign traces the
rule's path past its own stopping point. At every decision the rule's ratio
VOI/cost is computed (`autolab.agents.voi.voi_ratio`): above 1 means continue.

- A campaign **violates** monotonicity if, after the first state with ratio <= 1, a later
  state has ratio > 1 (a *re-entry*).
- Each re-entry is attributed to what changed the belief on the step before it: a GP
  hyperparameter **refit** (a non-Bayesian jump), an ordinary accepted **reading**, or
  **other** (a failed or rejected reading).
- **Value of re-entering:** the net utility of stopping at the first stop versus at the
  first stop after the last re-entry (what a rule that followed every re-entry would do).

## Results

| | AgNP | Crossed barrel | P3HT | Perovskite | All |
|---|---|---|---|---|---|
| Campaigns that re-enter after the first stop | 56% | 83% | 66% | 54% | **65%** |
| Post-stop steps that say "continue" | 8% | 21% | 17% | 11% | 14% |
| Re-entries after a refit / a reading | 37% / 62% | 26% / 73% | 47% / 52% | 66% / 34% | 42% / 58% |
| Net utility change from following the re-entries (violating campaigns) | **+0.22 (z 3.6)** | +0.04 (z 0.5) | **−0.29 (z −3.8)** | **−0.20 (z −4.5)** | −0.06 (z −1.6) |

Even ignoring refits, 48% of campaigns re-enter after an ordinary Bayesian update, so the
non-monotonicity is not just an artifact of hyperparameter refitting. The rule first stops
after a median of 11 experiments.

## Findings

1. **The environment is not monotone**, so the Chow–Robbins–Siegmund argument does not
   explain the one-step rule's performance.
2. **The value hidden in re-entries depends on the dataset, in opposite directions.** On
   P3HT and Perovskite the first stop is right and continuing loses 0.2–0.3. On AgNP the
   one-step rule stops too early: continuing gains 0.22.
3. **This matches the leaderboard.** AgNP is the dataset where the one-step rule trails
   most (0.49, against about 0.6 for agents that run more experiments, such as the gates,
   batch-Q stopper and sparse sampling).

Caveats: "following the re-entries" is one counterfactual policy, not the optimum; the
ratio considers only the top 8 untested candidates and ignores outliers, as the rule does.
