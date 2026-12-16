# WP2 comparison plan: agent against stronger baselines (frozen before the full run)

Written 2026-12-11, after the step-7 evaluation (`eval-v1`) and before any full baseline
run. Frozen at git tag `compare-v1`; the analysis is `bench/analyze_compare.py` at that tag.
Changes after the freeze are listed at the bottom. Before the freeze the baselines were run
only on three datasets (linear 0.3 rep 3, xor 1.2 rep 3, noise_missing rep 6) to test the
code and time it.

## Question

The step-7 agent found more planted patterns than the fixed survey (20 tests). Is that
because it searches well, or only because it tries more kinds of test? A fixed battery that
tries every test of the kinds the agent uses, with the same score and the same error control,
answers this. Standard dependence screens show what an analyst's usual tools find.

## Data

The 312 evaluation datasets of `eval-v1` (plant reps 3-9, noise reps 6-39), same data seeds,
same exploration/held-out split (seed 0, 30 % held out).

## Arms (no model calls)

| tag | arm | tests per dataset |
|---|---|---|
| `compare_exhaustive` | exhaustive battery, compression score | 263 |
| `compare_screen_linear` | largest canonical correlation (Pearson r for two numeric columns) | 21 |
| `compare_screen_rank` | the same on ranks (Spearman) | 21 |
| `compare_screen_dcor` | distance correlation | 21 |
| `compare_screen_hsic` | HSIC, Gaussian kernel, median bandwidth | 21 |
| `compare_screen_mi` | mutual information, KSG estimator, k = 10, copula transform | 21 |

Exhaustive battery (`bench/baselines.py`): identity and each column's row order against row
shuffles (7); sort by each column keeping the rest (6); each ordered pair, coarse and fine
sort keys (60); each two-key sort of a pair against each third column, 2 or 4 bins (120);
k-means with k = 2 and 4 on every pair and triple of columns, the rest kept (70). Same
compression score, Bonferroni over all 263 tests on the exploration part, confirmation on
the held-out part at alpha / candidates (`run_survey` unchanged).

Screens: every column pair (15) and every column against row position (6). Categorical
columns are one-hot coded; rows missing either value are dropped. Each statistic is compared
with 64 shuffles of the second column, with the same p-value rule as the compression tests
(empirical p, Gaussian tail when the real value beats every shuffle). Bonferroni over the 21
tests, confirmation of candidates on the held-out part at alpha / candidates. A confirmed pair
claims a link; a confirmed column-against-row-position claims row order. k = 10 for the MI
estimator was chosen in the smoke test because k = 3 had about a third of the power at the
same cost (a weak baseline would flatter the agent).

Comparison arms already run: `table_run2` (survey) and `eval_agent_r1..r3` (`eval-v1`).

## Outcomes

Detection uses the frozen criteria (`table_criteria.py`). A secondary "loose" detection also
counts, for grouping targets (groups, xor), a true link claim between two planted columns.
Pairwise screens cannot make grouping claims, so loose detection is the fair measure for them.

- **P1 (primary). Agent against the exhaustive battery.** On the 210 plant datasets, exact
  McNemar between each agent repeat and the exhaustive battery, frozen detection. Reading,
  fixed now:
  - exhaustive detects at least as many as agent r1 (exhaustive-only >= agent-only): the
    agent's gain over the survey is matched by a larger fixed battery. The paper's claim then
    rests on efficiency (tests used, S1) and on the other shapes, not on finding more.
  - agent-only > exhaustive-only in all three repeats and p < 0.05 in r1: the agent finds more
    than a battery thirteen times the survey's size.
  - otherwise: no significant difference; the agent matches the battery with fewer tests.
  False-claim datasets for the exhaustive arm are reported next to it (limit as in `eval-v1`:
  at most 3 of 312).
- **S1.** Tests per dataset: agent (median, max), survey, exhaustive.
- **S2.** Agent r1 against each screen, loose detection, exact McNemar, Holm over the screens.
  False-claim datasets and noise false alarms per screen.
- **S3.** Per plant and strength tables, frozen and loose, for every arm.
- **S4.** CPU seconds per dataset per arm.

## Running

`bash scripts/run_compare.sh` (the script
waits for it), 6 workers. With early stopping (change 1), measured on 8 rehearsal datasets
with 1 process: exhaustive 48 s per dataset, dcor 6 s, hsic 8 s, mi 6 s, linear and rank
under 1 s; about 6 CPU hours in all, about 1 to 1.5 hours of wall time. Results are appended;
a stopped run resumes where it stopped. No API cost. S4 (CPU seconds) is reported with early
stopping on; the survey and agent arms ran without it.

## Changes after the freeze

1. 2026-12-11, before any full run (faster tests). Early stopping: a test
   stops drawing shuffles once a shuffle scores at least as well as the real data (every
   coder, for the compression score). Its p-value is then at least 2/65 (times the number
   of coders), above every threshold used (at most alpha = 0.01), so every candidate and
   confirmation decision is the same as with all 64 shuffles. Checked on rehearsal datasets
   (reps 0-2, outside the evaluation set): identical confirmed findings with and without
   early stopping in 23 of 23 comparisons (3 exhaustive, 4 per screen); exhaustive 3.7x
   faster, screens 5 to 10x. Fewer shuffles overall was not adopted, because it would change
   the p-value rule against the survey and agent arms. Re-frozen at tag `compare-v2`.
