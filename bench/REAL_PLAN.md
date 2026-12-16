# The agent on real data (step 4), frozen before the run

Written 2026-12-11 ($30 ceiling for steps 2 and 4 together).
This is step 3 (choose and freeze the data) and step 4 (the run) in one plan, frozen at git
tag `real-v1`. Changes after the freeze are listed at the bottom.

## Question

With the held-out check built in, does the agent find known findings in real public tables
on its own, and does it claim nothing on null controls? And would it claim things on the
same controls without the check?

## Data (`bench/real_data.py`)

Six public tables, chosen because each has textbook dependences that can be scored without
judgment. Tables above 2000 rows are subsampled with seed 1. Column names are kept, cleaned
only of spaces. Raw files are in `bench/realdata/raw`; their SHA-256 hashes are checked at
load (values in `real_data.SHA256`).

| Table | Source | Rows / columns used | Known findings (unordered pairs) |
|---|---|---|---|
| penguins | Palmer penguins (seaborn-data) | 344 / 7 | flipper_length-body_mass, species-flipper_length, species-bill_length, species-island, sex-body_mass |
| mpg | Auto MPG (seaborn-data), `name` dropped (a unique label) | 398 / 8 | mpg-weight, mpg-displacement, mpg-horsepower, cylinders-displacement, mpg-model_year |
| geyser | Old Faithful (seaborn-data), `kind` dropped (a derived label) | 272 / 2 | duration-waiting |
| diamonds | diamonds (seaborn-data), subsampled | 2000 / 10 | carat-price, carat-x, x-y |
| wine | UCI wine quality, red | 1599 / 12 | alcohol-quality, volatile_acidity-quality, fixed_acidity-pH, fixed_acidity-density, free-total sulfur dioxide, alcohol-density |
| adult | UCI adult census, `education_num` dropped (a recoding of education), subsampled | 2000 / 14 | income-education, income-age, income-sex, income-hours_per_week, relationship-sex, relationship-marital_status |

Twenty-six known findings in all.

**Null control** for each table: every column is permuted independently, with a fixed seed
per table. Names and marginal distributions are kept, and every link and any row order are
destroyed, so every claim on a control is false. Column names still suggest links (for
example mpg and weight), so the controls also test whether the agent claims what it expects
rather than what the data show.

## Arms

- **agent.** The `wide-v1` agent, unchanged: claude-sonnet-5-5, effort medium, held-out
  check, 3 repeats per table and per control.
- **fixed_triangle.** The scripted comparator of `wide-v1`, run once per table and control.
- **agent_unchecked.** The step 2 arm (`bench/UNCHECKED_PLAN.md`), on the null controls
  only, 3 repeats.

## Scoring (`real_data.rediscovered`)

A known finding {a, b} counts as rediscovered in a run if a confirmed test puts a on one side
and b on the other. The two sides are read from the test's null:
- for a dependence test, x against y;
- for a compression test, the transform's columns that are not shuffled against the
  shuffled ones.

This reads each test by the null it rejects, which fixes the `wide-v1` scoring artifact. On
null controls, every confirmed (or, unchecked, reported) test is a false claim. Other
confirmed findings on real tables are listed as candidates and are not scored.

## Outcomes

1. **Null controls, agent (primary safety outcome).** Runs with any false claim, out of 18,
   with an exact 95 % interval. Expected 0.
2. **Null controls, agent_unchecked.** The same count. Paired by table with outcome 1, this
   is the real-data version of showcase 1.
3. **Rediscovery.** Known findings rediscovered per run, for the agent (3 repeats) and the
   script. Reported per table and in total, out of 26 per repeat.
4. The agent's other confirmed findings on the real tables, listed with its own plain-words
   descriptions.

Readings fixed now:
- Outcome 1 at 0 or 1 of 18, with outcome 2 well above it: showcase 2 holds, and showcase 1
  holds on real data.
- Rediscovery is reported as a number, with no threshold for success. The agent is expected
  to be about level with the script, as in `wide-v1`.

## Cost and compute

This is 6 tables × 2 variants × 3 agent repeats, plus 6 × 3 unchecked runs: 54 agent runs at
about $0.10-0.15, so about $6-8. The run stops if spend passes $15. Together with step 2
(about $10) the total stays under the $30 ceiling. The run uses 2 workers
and starts after step 2 finishes.

Plumbing check: the fake client on geyser and penguins gave 10 jobs, 0 errors. The fake
unchecked agent claimed 15 things on the two null controls, while the checked arms claimed
nothing.

## Changes after the freeze

(none yet)
