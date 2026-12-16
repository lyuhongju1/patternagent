# Table benchmark: criteria (frozen before the first run)

Written 2026-12-10, before any table benchmark result was seen. Frozen at git tag
`table-criteria-v1`. Changes after the first run must be listed at the bottom with the reason,
and results from before the change reported as such.

Before the freeze, one dataset per plant at its largest strength (seed 12345, outside the
benchmark's seeds, 16 shuffles) was run once as a plumbing check. All nine ran and every
battery item mapped to a known claim kind. That check was not used to choose strengths.

## Detector under test (step 4)

`patternagent.survey.run_survey` with `TableAdapter()` and defaults: held-out fraction 0.3
(random rows, order kept within each part), alpha 0.01, Bonferroni over the battery on
exploration and over the candidates on held-out, 64 shuffles per test, scorer `best`,
16 bins per column. Battery for six columns: 26 tests (row order, 6 single-column
dependence, 15 pairs, 4 cluster splits).

## Data

n = 2000 rows, six columns (two Gaussian, one t3, one 4-level categorical, one integer 0-4,
one lognormal), column order shuffled per dataset. Plants are in `table_plants.py`.

| plant | strength | target claim | planted structure |
|---|---|---|---|
| noise_mixed | none | none | independent columns |
| noise_missing | none | none | independent, 10 % cells missing at random |
| noise_lumpy | none | none | bimodal, heavy ties, rare categories; independent |
| linear | r: 0.05 0.1 0.15 0.2 0.3 | link g1-g3 | correlation |
| nonmono | s: 0.1 0.2 0.3 0.5 0.8 | link g1-g3 | g3 depends on g1², zero correlation |
| catmean | d: 0.05 0.1 0.2 0.3 0.5 | link cat-g3 | mean of g3 by category |
| groups | shift sd: 0.2 0.3 0.5 0.8 1.2 | grouping | hidden 3-group label shifts g1, g2, g3 |
| xor | s: 0.3 0.5 0.8 1.2 2.0 | grouping | g3 depends on sign(g1)·sign(g2); every pair independent |
| drift | total drift (sd): 0.25 0.5 1 1.5 2 | row_order | g3 trends along rows; no column links |

Tempting fakes: noise_lumpy (strong marginals, nothing linked), xor (any pairwise link claim
is false), drift (any link claim is false).

## Claims and truth

The mapping from (transform, null) to a claim and the truth test are in `table_criteria.py`.
A claim is false if the truth does not support it; "other" is always false. Detection means a
true claim of the target kind that covers the planted columns.

Expected in advance: the battery has no two-key sorts, so xor can only be found by a cluster
split that happens to put g1 and g2 together on one side; low xor detection is a known gap
of the fixed survey and a candidate for the agent's focused search (step 7).

## Outcomes

1. Detection rate per plant and strength.
2. False-alarm rate on noise: fraction of noise datasets with any confirmed claim.
3. False-claim rate per plant: fraction of datasets with any confirmed false claim.

Replicates: 10 per (plant, strength), 40 per noise plant. Dataset seeds are
crc32("table|plant|strength|rep").

## Changes after the first run

1. 2026-12-10, after `table_run1`. Detector change, not a criteria change.
   In run1, drift plants at strengths 1.5 and 2 gave false "grouping" claims in 9 of 20
   datasets. Cause: the cluster test's null (`permute_all`) destroyed the row order of the
   kept columns, while the transform's stable sort keeps row order within each cluster, so a
   row trend looked like a link. The pair test had the same flaw for tied sort keys (null
   permuted the kept column). Fix: pair tests now permute the key column, cluster tests
   permute the `on` columns together (`permute_columns`); kept columns keep their row order
   in real and shuffled data alike. The claim mapping in `table_criteria.py` accepts both
   null forms; truth tests, plants, strengths and outcomes are unchanged. run1 numbers are
   reported as they were; run2 is the first run of the fixed detector, and its strengths
   and plants were fixed before run1, not chosen after seeing it.
2. 2026-12-10, during the agent rehearsal (38 of 108 datasets, before the step-7 evaluation
   is frozen). The claim mapping now reads a test by what it asserts, not by its exact form:
   any null that shuffles one side of a sort or cluster away from the other maps to a link
   (one column each side) or a grouping (otherwise), and sort parameters such as `bins` do
   not change the claim. Cause: the agent tested the true g1-g3 link with variants
   (`permute_columns` on the kept column, `bins=20`) that the old mapping labeled "other",
   which always counts as false. Truth tests are unchanged. Rescoring table_run1 and
   table_run2 with the new mapping changes no row. Same day, after the full rehearsal:
   `select(cols) | <shuffle>` also maps to a row-order claim (the agent localized the drift
   to g3 with it in 7 drift datasets; the old mapping called it "other").
