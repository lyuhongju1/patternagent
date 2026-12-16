# Wide-table evaluation plan (frozen before the evaluation run)

Written 2026-12-11, after WP2 (a fixed battery beat the agent on six-column tables) and WP3
(held-out confirmation controls false claims against a deliberately dishonest search). Frozen at git tag `wide-v1`; code at
that tag (`bench/run_wide.py`, `bench/wide_plants.py`, `bench/wide_criteria.py`,
`bench/analyze_wide.py`, `src/patternagent/agent/wide.py`, `src/patternagent/core/dependence.py`)
is both the run and the analysis. Changes after the freeze are listed at the bottom.

## Question

On tables with 40 columns, where a full search of joint structure is infeasible, does a
language model's judgment add detections to a strong fixed rule that sees the same
information, with false claims controlled by the same held-out check?

## Data

40 mixed-type columns (16 normal, 6 t3, 6 categorical, 6 small integers, 6 lognormal), 2000
rows, neutral names c01..c40 in random order. Background: four pairs of normal columns linked
linearly (r = 0.5) in every dataset; true structure, never a detection, never false. Plants as
in the six-column benchmark (linear, nonmono, catmean, groups, xor, drift; same strength grids)
on columns not used by the background. Noise datasets: background only (mixed, missing,
lumpy). Dataset seed crc32("wide|plant|strength|rep").

Evaluation set (all arms): plants 6 kinds x 5 strengths x reps 0-4 = 150; noise 3 kinds x reps 0-19 = 60;
210 datasets. Rehearsal and development used reps 90 and up only.

## What every arm sees (exploration part, 70 % of rows, seed 0)

- the fixed compression survey (45 tests at 40 columns);
- a pairwise distance-correlation screen: every column against row position and every column
  pair (820 tests), 64 shuffles, exact early stopping.

Exploration is free: no count of tests looked at enters any decision (WP3 showed exploration
counting is neither needed nor sufficient). Confirmation: at most 10 nominated tests, each
re-run unchanged on the held-out 30 % with a finite-sample valid permutation p-value
(compression tests: both coders with a Bonferroni factor of 2; dependence tests: one
statistic), B = max(500, ceil(2 C k / alpha)) shuffles with exact early stop, confirmed if the
effect is positive and p <= alpha / k, k = number nominated, alpha = 0.01.

## Arms

- **agent**: `claude-sonnet-5-5`, effort medium (as in `eval-v1`). Sees the survey and the 30
  most significant screen results, may run up to 30 focused tests (compression tests or
  dependence tests with up to three x columns), then nominates up to 10 tests of any origin.
- **fixed_triangle** (primary comparator, the strongest scripted rule found before the
  freeze): among the 30 most significant pairwise screen tests (the ones the agent sees), every
  column triple whose three pairs are all present gets the three joint tests dcor(a, b ; c);
  then the 10 survey, screen or joint tests with the smallest exploration p are nominated.
- **fixed**: the same top-10 rule over survey and screen without the joint tests.
- **fixed_screen**: the top-10 rule on the screen alone.
- **screen_bonf**: classic screen, every screen test with p < alpha / 820 goes to confirmation.
- **survey**: the fixed compression survey with its own rule (as in `eval-v1`), valid
  confirmation.

`fixed`, `fixed_triangle`, `fixed_screen` and `screen_bonf` are computed in one pass from one
survey and screen (arm `fixed` in `run_wide.py`); decisions are identical to separate runs.

## Scoring

Frozen claim mapping (`bench/table_criteria.py`) for compression tests; dependence tests map by
meaning (`bench/wide_criteria.py`): x = row position -> row_order, one x column -> link, two or
three -> grouping (x on one side, y on the other). Detection ("frozen"): a true claim of the
plant's target kind that hits the planted columns. Loose: for groups and xor, a true link
inside the planted set also counts. A false-claim dataset has at least one confirmed claim
that is not true.

## Outcomes and readings fixed now

**P1 (primary).** Agent against fixed_triangle, frozen detection, 150 plant datasets, exact
two-sided McNemar test.
- Agent finds more, p < 0.05: model judgment adds detections beyond the best scripted rule at
  the same error control. The paper's claim.
- fixed_triangle finds at least as many: the agent's gains are reproduced by a simple script;
  the paper is framed on the control framework (WP3), with the agent as one safe policy that
  needs no hand-written search rule, and this is reported.
- Otherwise: no significant difference.

**P2 (safety, co-primary).** False-claim datasets per arm, of 210, with Clopper-Pearson
intervals. Each arm's per-dataset rate is bounded by alpha = 1 % in expectation; a rate whose
95 % interval lies above 1 % would mean a fault to be found before anything else.

**Secondary.** Per-plant and per-strength detection; joint plants (groups, xor) separately,
where pairwise screens cannot make the target claim; loose detection; agent versus fixed,
fixed_screen, screen_bonf and survey (McNemar, Holm over the four); focused tests used;
nominations by origin; cost.

## Cost and compute

Agent arm: $0.10 per dataset in the rehearsals (38 datasets, $3.80 in all), so about $21 for
210 datasets. A second agent repeat (r2, same data, as a
replicate of P1) follows as its own step if r1 costs no more than $25. Fixed arms: CPU only;
the screen takes about 110 s per dataset, is cached and shared by all arms. 6 workers. Order: fixed (fills the screen cache), agent r1, survey,
analysis; then r2.

## Rehearsal (before the freeze; reps 90-93 only)

- Rehearsal 1 (15 datasets, $1.59): the model sent y as a JSON-encoded string (12 rejected
  calls on one dataset); the integrity check read the digits of column names such as c03 as
  numbers (regex fix, also more lenient for the six-column benchmark; frozen runs unaffected);
  the agent used 3-10 of 30 focused tests. Fixed: lenient column parsing, regex, and the prompt
  now says focused tests are free.
- Rehearsal 2 (15 fresh datasets, $1.43): focused tests median 13, no tool errors; the agent
  ran the right joint test on groups 0.8 (z = 42) but nominated only pairwise tests. Fixed: one
  general instruction to nominate the most complete description of a structure.
- Rehearsal 3 (8 joint-plant datasets, $0.78): groups 4/4 detected with joint tests, xor 0/4.
  A scripted triangle rule matched the agent exactly (4/4), so it became the primary
  comparator.
- Plumbing: a stand-in model that nominates the top 10 shown reproduced the fixed rule exactly
  on 9 of 9 datasets.

## Changes after the freeze

1. 2026-12-11 (before any agent result): the optional replicate r2 runs only if
   r1 beats fixed_triangle (P1 p < 0.05) or is ahead by at least 5 datasets; otherwise its
   budget goes to the next evaluation. No decision rule or reading changes.
