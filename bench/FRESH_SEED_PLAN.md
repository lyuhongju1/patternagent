# Fresh-seed rerun of the held-out check (frozen 2026-12-17, before any run)

## Why

The proposition assumes that the held-out shuffles are drawn independently of the data. In
the archived runs they came from a generator seeded by hashes of the test and of the held-out
rows. The archived decisions are kept as the historical record. This rerun checks them with
shuffles that are independent of the data, so that the bound of the proposition applies to
the rerun as stated.

## What runs

`bench/reconfirm_fresh.py`. CPU only, no model calls, no cost.

- Scope: every frozen nomination of every checked run in confirm-v1 (arms agent and
  agent_hidden) and confirm-m2 (arm agent), real tables and shuffled controls; 396 runs.
- Each nomination is retested on the run's own held-out rows (hash checked against the
  run's split lock), with its transform as frozen, at the run's threshold alpha / k
  (alpha = 0.01), with the archived number of shuffles.
- Shuffles come from one master seed drawn once from the operating system
  (`secrets.randbits(128)`) when the run starts, after this plan and the script are
  committed and tagged. The seed is saved in `bench/results/reconfirm_fresh_seed.json`. Each
  run's generator depends on the master seed and the run's key only.
- Every test draws all its planned shuffles (no early stop), so each value is a full Monte
  Carlo permutation p. (Changed, see amendment 1.)
- Confirmed tests of one column on m > 1 others are followed by the pairwise retest of
  `bench/rescore_pairwise.py` (alpha / (k m)), also with fresh shuffles.
- Before the run, `--check` reproduced archived runs with the old generator digit for
  digit (8 runs, 29 tests, 0 mismatches).

## What is reported

The number of decisions that change, each change listed, and the pre-specified outcomes
recomputed from the fresh decisions: relationships found (2 of 3 runs), the comparison with
the ten-claim script (Tango, margin 15 points), runs and tables with a claim on the
controls, and the same for the pairwise rescoring. These are reported next to the archived
results and do not replace them. No rule is tuned to the rerun, and it is run once.

## Amendment 1 (2026-12-17, before any result was read)

Drawing every planned shuffle ran at about ten minutes per run at idle priority (2 of 396
runs in 20 minutes), more than a day in all. The run was stopped, its two finished rows were
deleted unread, and the rerun now uses the early-stopping rule of the check itself: drawing
stops once no outcome of the remaining shuffles can change the decision. Decisions are
identical to those of a full draw. A confirmed test still draws all its shuffles; a test that
stops early is flagged and carries a lower bound on p, not a p-value. The master seed drawn
at the first start is kept.
