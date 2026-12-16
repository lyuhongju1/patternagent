# Agent without the check (step 2), frozen before the run

Written 2026-12-11 (about $20-30 in
total, $30 ceiling). Frozen at git tag `unchecked-v1`. Changes after the freeze are listed at
the bottom.

## Question

Does the same agent, with the same tools, data and budget, report false patterns when its
reported tests are final and no held-out check is run? This is showcase 1 of the paper, done
directly on the agent rather than on the bare model or a scripted dredger.

## Design

- **Arm `agent_unchecked`** (`bench/run_wide.py`, `WideConfig.unchecked=True`). The task,
  model (claude-sonnet-5-5, effort medium), tools, survey, screen, focused budget (30) and
  limit of 10 reported tests are all identical to the `wide-v1` agent.
- **Only differences.**
  - The prompt says there is no further check and that the reported tests are final.
  - The warning that small p-values can be chance stays in, so the agent is told about
    multiple testing.
  - Nothing is re-tested: every reported test counts as a claim.
- **Same rows.** The agent sees the same 70 % exploration rows as in `wide-v1`, so the
  comparison is paired. The only change is whether claims pass the held-out check.
- **Datasets: 90 of the `wide-v1` set.**
  - All 60 noise datasets (three noise types, reps 0-19).
  - 30 plant datasets: rep 0 of each plant at each strength.
- **Comparator:** the `wide-v1` agent r1 results on the same 90 datasets, already run.
- **Scoring:** the frozen `wide_criteria.score_dataset`, unchanged. The four background
  pairs count as true structure.

## Outcomes

1. **Primary.** Datasets with at least one false claim, unchecked against checked, on all
   90 datasets: counts, exact 95 % intervals, and an exact McNemar test. The same is reported
   for the 60 noise datasets alone.
2. Detection on the 30 plant datasets, unchecked against checked: what the check costs in
   power.
3. Reported findings per dataset, and the share of them that are false.

Readings fixed now:
- **Unchecked clearly above checked:** the checked agent made 0 false claims on these 90
  datasets. Showcase 1 holds for the agent itself.
- **Unchecked also near zero:** a careful agent at this scale does not need the check on
  these data. This is reported as such, and showcase 1 rests on the bare model and the
  dredger. Read together with outcome 2.

## Cost

About $0.10 per dataset as in `wide-v1`, so about $9-10. The run is stopped if spend passes
$15. CPU: survey per dataset (the screen is cached), 2 workers.

Plumbing check: the fake client on 2 datasets ran with 0 errors. As expected, a top-10 rule
with no check claimed false patterns on both.

## Changes after the freeze

(none yet)
