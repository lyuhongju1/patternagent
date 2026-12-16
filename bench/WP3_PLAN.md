# WP3 plan: the held-out guarantee under data dredging (frozen before the run)

Written 2026-12-11, after WP2. Smoke-tested on two of the 300 datasets (noise_mixed and noise_lumpy rep 100) to check the
code and time it: no claim under A-D on either; on noise_lumpy the best-test dredger made a
claim without the held-out part (A1) that neither held-out rule confirmed. Frozen at git tag `wp3-v1`; the script
`bench/wp3_adversary.py` at that tag is both the run and the analysis. Changes after the
freeze are listed at the bottom.

## Question

The paper's central claim is that held-out confirmation bounds false discoveries at alpha
whatever the search did on the exploration part. Does that hold against a search built to
fool it, and what does each safeguard contribute?

## Data

300 pure-noise tables never used before: noise_mixed, noise_missing, noise_lumpy, replicates
100-199 each (`table_plants.py`, n = 2000, six mixed columns). Any confirmed claim is false.

## Search policy (the dredger)

On the exploration part (70 %): run the 26-test survey honestly (64 shuffles). Screen all 263
exhaustive-battery tests with 16 shuffles each, rank by p, keep the 20 most significant not in
the survey, and evaluate those with 64 shuffles. Report only these 46 tests; the others are hidden. alpha = 0.01.

## Decision rules compared (same data, same candidates)

- **A.** No held-out part; claim every reported test with p < alpha / 46 (the dredger's own
  count). This is what an unconstrained search could report.
- **B.** No held-out part; Bonferroni over every test looked at (26 survey tests plus the
  battery tests not in the survey, 278 in the smoke test).
- **C.** Candidates from A confirmed on the held-out part with the current rule (64 shuffles,
  Gaussian tail, Bonferroni over candidates), as in `eval-v1` and `compare-v2`.
- **D.** Candidates from A confirmed with the finite-sample valid rule (Monte Carlo
  permutation p, both coders with a Bonferroni factor, at least 500 shuffles).

Maximal dishonesty, scored the same way: the dredger reports only its single most significant
test and judges it at alpha (**A1**, no held-out), then confirms it on the held-out part with
the current rule (**C1**) or the finite-sample valid rule (**D1**). Rule A on its own gives the
held-out check few candidates to reject; A1 is the hard test of it.

## Outcomes

Share of the 300 datasets with at least one claim, per rule, with exact (Clopper-Pearson) 95 %
intervals; also per noise type.

Readings fixed now:
- D and D1 at or below 1 % (upper interval end near or below about 2.5 % with 300 datasets)
  is what the guarantee predicts; D1 is the primary outcome. D clearly above 1 % would mean an implementation fault, to be found
  before anything else.
- C and C1 near D and D1 support the frozen `eval-v1` and `compare-v2` numbers; C clearly above 1 % means
  the Gaussian tail was anti-conservative in practice.
- A1 well above 1 % shows that the held-out check, not the search policy, is what controls
  false claims. B shows how much an honest count alone recovers.

## Cost

CPU only, about 40 s per dataset, about 35 minutes with 6 workers on one machine.

## Changes after the freeze

**Change 1 (2026-12-11; frozen before running, tag `wp3-add-v1`).** An
addendum, `bench/wp3_addendum.py`, run on the same 300 noise datasets. Nothing above changes.
The dredger is the same but runs on all rows, with no held-out part. Two new rules, both with
Monte Carlo permutation p-values that are valid for a single test fixed in advance: fittable
steps are refit on every shuffle, p = (1 + count)/(B + 1) per coder, with Bonferroni over the
two coders and no Gaussian tail. Fresh shuffles are used (seed 11).
- **A1v.** Report the single most significant test, judged at alpha with 500 shuffles.
- **Bv.** Bonferroni over every test looked at (survey plus screen, 278 in the smoke test),
  each at alpha / n_looked, with (B + 1) >= 2 * 2 * n_looked / alpha (B = 111,200 at 278). A
  test stops once it can no longer pass.

Readings fixed now:
- A1v well above 1 % shows that valid p-values alone do not protect a search that reports its
  best test. Selection is the problem, not the p-value.
- Bv at or below 1 % (upper CI end near 2.5 %) is what validity predicts for honest counting.
  It is reported together with its cost in shuffles, and with the point that a model-driven
  search's "tests looked at" cannot be listed.
- Bv clearly above 1 % would mean an implementation fault.

Smoke test (noise_lumpy rep 100, scratch output): A1v claimed (p = 0.004), Bv no claim,
6,718 shuffles for Bv, 66 s. The run uses 2 workers.
