# Branch and bound (ADM ch. 22)

Forward search that skips branches it can prove are useless. It returns **exactly** the
forward-search value and action at the same depth, so it scores the same as forward search.
The only question is how much search it saves.

Code: `src/autolab/agents/online/branch_and_bound.py`; agents `bb2`, `bb3` (depth 2 and 3,
same settings as `fs2`, `fs3`). Test: `tests/test_branch_and_bound.py`.

## Bounds

| Bound | Value | Why it holds |
|---|---|---|
| Lower, U_lo(b) | V_stop(b), the value of stopping now | stopping is always available |
| Upper, U_hi(b) | (V − C_commit)⁺ · min(1, Σ_k P_b(f_k ≥ τ)) | the value of learning every working-set score for free; P_b(f_k ≥ τ) is a martingale under readings and min(1, ·) is concave, so no reading raises it in expectation |

So every experiment's value is at most −cost + U_hi(b), and the search:
- stops without expanding when V_stop(b) ≥ −cost + U_hi(b);
- skips the remaining experiments once one reaches −cost + U_hi(b).

## Results

- **Exact:** the tests check that values match forward search to 10⁻⁶ on states from all 4
  datasets, that whole campaigns are identical, and that the upper bound holds.
- **Leaderboard** (250 seeds × 4 datasets): `bb2` 0.298 (#2), `bb3` 0.293 (#4), against
  `fs2` 0.300 and `fs3` 0.293. 1–2 of 1,000 campaigns differ from the stored forward-search
  runs. Rerun in the same environment, forward search gives the same result as branch and
  bound on those campaigns. The stored runs were made in the reference environment, so
  those campaigns differ through GP-fit numerics, not pruning.
- **Search saved:** about 15% fewer nodes (145,800 → 123,240 on 8 test campaigns). The upper
  bound, "learn everything for free", is loose while many candidates might still meet the
  target, so pruning mostly happens late in a campaign or on hopeless pools.

**For the paper:** one sentence. Branch and bound reproduces forward search exactly (by
construction) with modestly less search, so it adds no new data point to the "deeper
planning doesn't pay" result. A tighter upper bound would make it faster, not better.
