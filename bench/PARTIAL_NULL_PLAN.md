# Partial-null controls on the confirmatory tables (frozen 2026-12-17, before any run)

## Question

The shuffled controls of confirm-v1 are global nulls, so they measure false claims only where
no structure exists. Does the check keep false claims rare on tables where real structure
remains next to columns that are null by construction?

## Data

Each of the 22 confirmatory tables (`bench/confirm_data.py`, same files, hashes and
subsampling) is copied with a seeded half of its columns (rounded down, at least one) shuffled,
each column independently (`bench/run_partial.py`, `shuffled_cols`, `partial_copy`). The other
columns keep their rows, so their mutual structure and row order survive. A shuffled column is
independent of every other column and of row position.

## Arms

- `agent`: the confirm-v1 agent (`claude-sonnet-5-5`, medium effort), unchanged, with the
  held-out check, 3 runs per table, split seed 0 as before.
- `agent_unchecked`: the same agent without the check, 1 run per table.
- `standard_bonf`: the standard script with Bonferroni over all pairs on the full table, once
  (no model, descriptive).

## Scoring (fixed here, `verdict` in `bench/run_partial.py`)

A confirmed claim is false when its null holds by construction:
- dependence test of y on x: y shuffled, or every x shuffled (a test against row position is
  false only if y is shuffled);
- compression test with two sides: every column its null permutes is shuffled;
- compression test without two sides: every column it uses is shuffled.

Every other claim is unscored (it may be true). Joint tests that mix shuffled and intact
predictors are counted and reported, not scored.

## Outcomes

Primary: tables (of 22) with at least one false claim in any checked run, with a one-sided 95%
upper bound; runs (of 66) with a false claim. The proposition predicts at most 1% per run.
Secondary: the same for the unchecked arm, and the one-sided McNemar test by table (unchecked
only against checked only). Descriptive: the standard script, unscored claims, mixed joint
tests.

## Cost and stopping

About 88 model runs at the confirm-v1 rate of about $0.06 per run, about $5. Cost cap $15 in
the script. A dry run with the fake client on two tables checked the plumbing (no cost). Each
job runs once; errors are rerun once and reported.
