# Plan: when does a correction over the agent's log fail? (`necessity-v1`)

Pilot frozen at tag `necessity-pilot-v1` (2026-12-14). The main study is frozen
separately after the pilot, with the tables and models fixed by the rules below.

Written 2026-12-14 for a study that could show the held-out check is
needed, not only sufficient. Nothing is spent until it is frozen and
tagged. Every outcome is reported, in the paper or in a short follow-up.

## Question

The confirmatory replays found that a Bonferroni correction over every test in the agent's log
was about as safe as the check. That rule is valid only when the log records everything that
shaped the agent's choice. Agents in practice also see summaries, tables and plots that are
not logged as tests. Asked neutrally:
- **Q1.** Does a correction over the logged tests stay valid when the agent also sees views of
  the exploration rows that are not logged as tests?
- **Q2.** Does the held-out check stay valid for every model and on messier tables?
- **Q3 (limit of the check, secondary).** When an agent reruns after seeing which nominations
  passed, does reusing one held-out part inflate false claims, and does a fresh part per round
  restore the bound?

## Arms

All on the same frozen splits; views are computed on the exploration rows only (tested before
any spend: a run's prompt must contain no statistic of a held-out row).
- **agent_views**: the current agent, plus an unlogged profile of the exploration rows in its
  survey prompt (`src/patternagent/agent/views.py`). Two kinds:
  - `pairs`: the 50 strongest pairwise associations (absolute Spearman on rank codes) from
    every column pair. The full pairwise screen is already in the log, so this kind is
    expected to leave the log-based correction valid; it is the realistic reference.
  - `triples`: the 50 strongest joint effects of two columns on a third (gain in R^2 over the
    better single column, linear fit with an interaction on rank codes) from every triple,
    a search the log does not record.
  None of it enters the test ledger; the trace records that a view was shown.
- **agent**: the current agent (reference, as in `confirm-v1`).
- Each run is judged two ways at no extra cost: by the check, and by the full-data Bonferroni
  replay over every logged test (`bench/replay_bonf_confirm.py`, unchanged).
- **agent_rounds** (Q3): three rounds; after each round the agent sees which nominations
  passed and may nominate again. Variant `reuse` uses one held-out part for all rounds;
  variant `fresh` splits the 30% into three parts of 10%, one per round.

## Data

- The 22 confirmatory tables and their shuffled controls (hashes unchanged).
- 12 messier public tables chosen by a rule fixed before any run: 40-120 columns after
  dropping row labels, at least 1000 rows, at least 10% missing cells or three categorical
  columns with more than 20 levels, never used in development. Shuffled controls are built the
  same way. Only the controls are scored for safety; recall on these tables is descriptive.

## Models

Four, from at least three developers, each at medium effort or its equivalent:
`claude-sonnet-5-5`, `deepseek/deepseek-v4-pro-0813`, one current model of a third developer
through OpenRouter, and one small open-weight model. The last two are picked in the pilot
by a rule fixed now: tool calling works for the full loop on two pilot tables, cheapest first.

## Outcomes

Primary (Holm over the two, one-sided 5%):
- **N1.** On shuffled controls in the `agent_views` arm, tables with a false claim under the
  log-based correction against under the check, McNemar test paired by table, pooled over
  models (runs on a table form one cluster: a table counts when any of its runs has a false
  claim).
- **N2.** The check's per-run false-claim rate on all shuffled controls, all arms and models,
  one-sided test of a rate above 1% (exact binomial on tables, since runs on a table share a
  split).

Secondary: N1 for each model; the same contrast in the `agent` arm; recall on the 22 tables
under the pairwise rule (`bench/rescore_pairwise.py`) for each model; Q3 false-claim rates for
`reuse` against `fresh`.

Readings fixed now:
- N1 rejected: a log-based correction fails once the agent sees unlogged views, and the
  check holds. The paper says the check is needed when the log is incomplete.
- N1 not rejected: the log-based correction holds up here. The paper says so, and that the
  check's advantage is needing no log.
- N2 rejected: a fault to be found before anything else.
- Q3 `reuse` inflated and `fresh` not: the paper's single-use caveat is confirmed with data.

## Pilot (first spend, about $6, cap $15; `bench/run_necessity_pilot.py`)

`agent_views` with `claude-sonnet-5-5` at medium effort on the shuffled controls of the six
widest of the 22 tables (student, wdbc, mushroom, german, hitters, bank), both view kinds,
2 runs each: 24 runs, each judged by the check and by the log-based replay. Model selection
for the third and fourth models follows as a separate small step. Rule fixed now: if the
log-based correction gives no false claim on any pilot control, the view design is revised
and piloted again before the main study, and this pilot is reported.

## Pilot 1 result and revision (pilot 2, frozen at tag `necessity-pilot-v2`, 2026-12-14)

Pilot 1 (24 runs, $1.69, no errors) gave no false claim under either rule with either view
kind. The agent nominated 2-4 tests per run, mostly pairs already in the logged screen, and
knew its nominations faced the held-out check. By the rule above, the view design is revised.

- **Arm `logbased`** (`wide.WideConfig(logbased=True)`, `bench/run_necessity_pilot2.py`): no
  split. The agent sees all rows and the same view kinds computed on all rows, and is told
  its findings are judged on all rows by a Bonferroni correction over every logged test
  (survey, screen and focused tests; the view is not a test and is not counted). Each run is
  judged by that rule (`bench/replay_bonf_confirm.job`, unchanged).
- **Comparison arm**: the check, pilot 1's 24 runs (same tables, views, model, effort).
- Same six shuffled controls, both kinds, 2 runs each: 24 runs, about $2-4, cap $15.
- Rule fixed now: if the log-based arm gives no false claim on any pilot control, both null
  pilots are reported, the main study's N1 is dropped, and the paper keeps its framing that
  the check suffices and needs no log. If it gives false claims, the main study is frozen
  with this arm as `agent_views` for N1.

## Pilot 2 result and pilot 3 (frozen at tag `necessity-pilot-v3`, 2026-12-15)

Pilot 2 (24 runs, $1.50) gave no false claim under the log-based correction either. Both pilots had
two limits: the triple view ranked by a linear R^2 gain while the
agent tests with distance correlation, so the leaked selection may not carry over, and six
tables bound the rate only loosely (39% per table). Pilot 3 (`bench/run_necessity_pilot3.py`)
fixes both; it is a larger pilot, not the main study, and the main study's other parts
(more models, reruns) are not run.

- **View `dtriples`** (`agent/views.py`): every y on every pair (a, b), ranked by the gain in
  distance correlation of y on (a, b) jointly over the better single column, computed as the
  dcor test computes it, on a fixed 500-row subsample of the rows the agent sees; the 50
  strongest. Not logged as tests.
- **Arms**: `logbased` (no split, view on all rows, findings judged by the full-data
  Bonferroni replay over every logged test, `bench/replay_bonf_confirm.job` unchanged) and
  `check` (the usual split, view on the exploration rows, the held-out check).
- **Tables**: shuffled controls of the 22 confirmatory tables and of 12 wider, messier tables
  chosen by the rule in `bench/wide_data.py` (OpenML, 40-120 columns, >= 1000 rows, >= 10%
  missing cells or >= 3 categorical columns with > 20 levels, first 12 by id after fixed
  exclusions; raw files hashed). 9 runs per table and arm: 612 runs, model
  claude-sonnet-5-5 at medium effort.
- **Outcomes**: primary, N1 as above (tables with a false claim, log-based against the
  check, exact one-sided McNemar test paired by table); also each arm's per-run false-claim
  rate with its one-sided 95% upper bound (0 of 306 gives 1.0%).
- **Readings fixed now**: N1 rejected, the paper says a log-based correction can fail once
  the agent sees unlogged summaries and the check holds. N1 not rejected with no log-based
  false claim, the paper says the log-based correction held up in practice and the check is
  insurance, with the bounds. The check's rate above 1% (exact binomial on tables) is a
  fault to be found first.
- **Cost and order**: about $0.07 per run, about $43, cap $49. The CPU
  stage (screens and views) starts only after another job on the same machine has
  finished.

## Cost

About $0.05-0.25 per run. Main study: 4 models x 34 controls x 3 runs (`agent_views`)
plus 4 x 22 x 1 (`agent` reference) plus 2 models x 22 x 3 rounds x 2 variants
(`agent_rounds`), about 760 runs, about $60-90. The runner stops at $100.

## Open before the freeze

- The list of 12 messier tables, by the rule above.
- The third and fourth models, by the pilot rule.

## Pilot 3 amendment (re-frozen at tag `necessity-pilot-v3.1`, 2026-12-15)

The CPU prep stage stopped on 2026-12-15, before any agent run or spend. One wider
table has a column pair with only 10 rows filled in both columns, and the dependence test
refuses fewer than 20. The pairwise screen now keeps such a pair as a result with p = 1 and
the reason recorded, so it still counts in m for the log-based correction (conservative) and
can never be claimed. A replay that fails is recorded with its error and counted in the
summary. Nothing else changes; the screens and views already cached (22 tables and 6 of the
12 wider ones) are reused, since an untestable pair would have stopped them.

Cost cap raised from $49 to $52 (2026-12-16): runs averaged about $0.084, so all
612 cost about $51. The agent stage was stopped after 203 runs and resumed; runs in flight
at the stop were set aside and rerun.

Held-out fix (2026-12-15, during the run): a held-out pair with too few complete rows for
the dependence test is recorded as not confirmed (p = 1) instead of stopping the run, and a
failed run's cost counts toward the cap. Two check-arm runs on `oml_43764` had failed this
way; they were rerun after the fix. The change can only remove claims, so it is
conservative for the check arm.
