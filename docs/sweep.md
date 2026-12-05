# Parameter sweep

**Question.** The information audit ([information_audit.md](information_audit.md)) found that
some agents, by construction, use less information than others: GP-EI ignores costs, only
MCTS and sparse sampling model outliers, and the gates and learned stoppers were fitted at
the default settings. Does that matter once the settings change, and which agent wins where?

Gate weights, learned stoppers and tuned settings are the ones retrained in the
information-audit PR (rerun with `python experiments/sweep.py --update --agents ...`).

Code: `experiments/sweep.py`, `experiments/plots/sweep.py`. Results: `results/sweep/`.
8 settings, one at a time with the rest at default; 4–5 values each; 4 datasets; 9 agents;
50 paired seeds: 57,600 campaigns (70,200 result rows: the default point is run once
and labeled under all 8 settings). The world and the agent's task model move together, so
every agent is told the true value. Fitted agents are **not** refit at each setting
("frozen", drawn dashed).

| Setting | Values (default in bold) |
|---|---|
| cost per experiment (cap kept at 50) | 0.002, 0.005, **0.01**, 0.02, 0.04 |
| experiment cap | 15, 25, **50**, 75, 100 |
| commit cost | 0, 0.05, **0.1**, 0.2, 0.4 |
| spec (pool quantile) | 0.8, 0.9, **0.95**, 0.98, 0.99 |
| reading noise (× replicate sd) | 0.25, 0.5, **1**, 2, 4 |
| failure rate | 0, 0.05, **0.1**, 0.2, 0.4 |
| outlier rate | 0, **0.05**, 0.1, 0.2, 0.3 |
| initial random experiments | 1, **3**, 5, 10 |

Agents: GP-EI, MCTS, the one-step rule, Pandora's Box stopping (Xie et al. 2025; GP-EI picks,
see `src/autolab/agents/pandora.py`), forward search (d=2), sparse sampling (d=2), the
hard-pool gates with and without the cost/VOI input, and two learned stoppers (BC of MCTS,
batch Q). The ch. 21 offline solvers (archived) and the model-based offline-RL agents are left
out: their solved policies (`.pkl`) are not committed.

## Figures (`results/sweep/figures/`)

- `info_matrix.png`: which agent's own logic reads each setting (from `access.csv`).
- `sweep.png`, `sweep_by_dataset.png`: net utility minus GP-EI's per setting value; line
  style from the audit (solid reads, dotted ignores, dashed fitted at default); the strip on
  top is the winner at each value (faded = not significant vs the runner-up).
- `winner_map.png`: winner per setting value × dataset, margin over the runner-up, and how
  many agents are statistically tied with it.
- `live_vs_frozen.png`: group means of the agents that plan with the told values vs the
  frozen agents, with GP-EI for scale.

## Findings

1. **No single winner.** In almost every cell 3–9 agents are statistically tied with the best
   (|z| < 2). The planners that use the told values (MCTS, one-step rule, forward search,
   sparse sampling) form one cluster everywhere; which of them comes out on top is mostly noise.
2. **Stopping agents beat GP-EI at every setting tested**, except at the cheapest cost (0.002),
   where experiments are nearly free and everyone ties with it (the cost-blind gate is 0.02
   below). The gap grows with
   cost (at cost 0.04, GP-EI −1.52 vs −0.01 for the best planner) and with the experiment cap
   (GP-EI always spends it all).
3. **Fitted-at-default agents fall behind as conditions get harder, and only then.** Mean net
   utility, planners minus frozen agents: 0.06 at the defaults, growing to 0.37 at cost 0.04,
   0.15 at a 100-experiment cap, 0.14 at 4× noise, 0.14 at the top-1% spec, 0.12 at commit
   cost 0.4. In easier conditions (low noise, loose spec, cheap experiments) the gap closes
   and the frozen agents tie or slightly lead.
4. **The commit-cost direction bug from the audit shows up in the outcome.** As commit cost
   rises from 0 to 0.4, MCTS / the one-step rule / forward search run fewer experiments
   (14.9→11.8, 12.7→8.9, 12.9→10.3); the +VOI gate and BC stopper run more (24.8→28.0,
   20.8→25.0), and the frozen group goes from 0.29 to −0.08.
5. **Modeling outliers did not pay off here.** MCTS and sparse sampling (which model outliers)
   do not pull away from forward search and the one-step rule (which rely on the belief's
   outlier filter) as the outlier rate rises to 0.3.

6. **A stopping rule that ignores reading noise breaks as noise grows.** Pandora's Box
   stopping treats one reading as revealing a candidate's value exactly. Against the one-step
   rule (same GP-EI picks, noise-aware stopping) it ties at low noise and falls behind as noise
   grows, because it keeps experimenting:

   | Reading noise (× replicate sd) | 0.25 | 0.5 | 1 | 2 | 4 |
   |---|---|---|---|---|---|
   | Pandora − one-step rule | −0.01 (z −0.7) | −0.01 (z −0.2) | −0.03 (z −1.0) | **−0.16 (z −4.3)** | **−0.23 (z −7.4)** |
   | Experiments run, Pandora / one-step rule | 12.7 / 10.9 | 15.9 / 12.0 | 22.8 / 12.7 | 31.2 / 13.3 | 38.9 / 9.8 |

   Averaged over the whole sweep: forward search 0.240, one-step rule 0.234, MCTS 0.228,
   sparse sampling 0.215, Pandora 0.187, GP-EI −0.086.

Caveats: one setting moves at a time (no interactions); frozen agents are not refit, so
finding 3 measures what happens when a fitted policy is deployed off its training settings,
not how good those methods could be if refit.
