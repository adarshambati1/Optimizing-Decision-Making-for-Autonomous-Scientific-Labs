# Simulator changes

A log of changes to the shared simulator in `src/autolab/sim/`. Every agent in the repo
runs on it, so a change here can shift everyone's results. Newest first.

---

## 2026-11-24: outlier check now runs before the GP hyperparameter refit

**Commit:** `9517532` · **File:** `src/autolab/sim/pomdp.py` (then `keira tests/autolab/pomdp.py`), `AgentState.observe()` ·
**Author:** Antonio · **Found by:** an external code review

### What was wrong

The agent refits its GP hyperparameters on the 5th reading and every 5th reading after
that. When a reading triggered a refit, `refit()` marked every reading not yet checked as
accepted before fitting. That always included the newest reading, the one that triggered
the refit. So a reading that the outlier filter would reject could still shape the fitted
hyperparameters. (The belief update itself was fine: after the fit, every reading is
replayed through the outlier check as before.)

### What changed

The triggering reading now goes through the same outlier check as every other reading
*before* the refit:

```python
if len(self.obs) == self.model.min_fit_points or self._since_refit >= self.model.refit_every:
    # Run the outlier check on this reading BEFORE it can enter the hyperparameter fit.
    m, b = self.model, self.belief
    self.good.append(is_good_reading(b.mu[k], b.Sigma[k, k], y, m.noise_var, m.outlier_prob,
                                     m.outlier_var))
    self.refit()
```

That is 6 added lines and nothing removed. Nothing else in the simulator changed: the GP
model, the outlier rule, the refit schedule, the scoring, the costs and the seeding are the
same.

### How often it mattered

Measured on 100 campaigns per dataset with the old code: in **2–8% of refits** the triggering
reading was one the filter then rejected, yet it was already in the fit.

| Dataset | Refits affected | One-step-rule campaigns affected | GP-EI campaigns affected |
|---|---|---|---|
| P3HT | 3.0–3.7% | 6/100 | 28/100 |
| Perovskite | 8.0–8.2% | 10/100 | 57/100 |
| Crossed barrel | 1.9–2.0% | 5/100 | 15/100 |

GP-EI is affected most because it always runs all 50 experiments, so it refits most often.

### Effect on results

GP-EI, MCTS and the one-step rule were rerun with the fix on the standard 250 seeds × 3
datasets, and compared seed by seed with the old code:

| Dataset | Agent | Before | After | Change (paired) | Campaigns that changed |
|---|---|---|---|---|---|
| P3HT | GP-EI | −0.054 | −0.006 | +0.048 (z = +1.8) | 49/250 |
| P3HT | MCTS | 0.283 | 0.279 | −0.004 (z = −0.3) | 27/250 |
| P3HT | One-step rule | 0.388 | 0.385 | −0.003 (z = −0.4) | 22/250 |
| Perovskite | GP-EI | −0.440 | −0.450 | −0.010 (z = −0.6) | 42/250 |
| Perovskite | MCTS | −0.076 | −0.071 | +0.005 (z = +0.6) | 28/250 |
| Perovskite | One-step rule | −0.061 | −0.058 | +0.003 (z = +0.6) | 20/250 |
| Crossed barrel | GP-EI | 0.201 | 0.205 | +0.004 (z = +0.2) | 23/250 |
| Crossed barrel | MCTS | 0.293 | 0.286 | −0.007 (z = −0.6) | 33/250 |
| Crossed barrel | One-step rule | 0.298 | 0.295 | −0.003 (z = −0.3) | 21/250 |

- **Every change is within noise** (|z| ≤ 1.8). MCTS and the one-step rule move by at most
  0.007; GP-EI on P3HT moves most.
- **No ranking or conclusion changes.**

### What this means for you

- **Saved numbers won't reproduce exactly.** Every result file in `results/` was produced
  before `9517532`, with the old code. Rerunning a study with the same seeds now gives
  slightly different values, because 8–20% of campaigns play out differently.
- **Conclusions should hold:** every agent shares the simulator, so paired comparisons are
  affected alike, and the measured shifts are within noise.
- **Most likely to move noticeably:**
  - GP-EI's absolute scores
  - anything with many outliers, such as the 20%-outlier robustness test
    (`experiments/robustness.py`)
- **To reproduce an old result exactly,** swap in the old simulator file temporarily. (At
  that commit it lived at `keira tests/autolab/pomdp.py`; its imports still work in
  `src/autolab/sim/`.)
  `git show 396f3b1:"keira tests/autolab/pomdp.py" > src/autolab/sim/pomdp.py`
  Restore it afterwards with `git checkout -- src/autolab/sim/pomdp.py`.

### Tests

`tests/test_sim.py` has a new test,
`test_rejected_reading_never_enters_the_hyperparameter_fit`. It feeds four ordinary
readings and then an absurd fifth one, which triggers the first refit, and checks that the
fifth is rejected and the hyperparameters were not fitted on it. The test fails on the old
code and passes on the new. All of Keira's other tests still pass.
