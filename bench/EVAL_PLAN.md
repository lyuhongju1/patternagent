# Step 7 evaluation plan (frozen before the evaluation runs)

Written 2026-12-10, after the three-arm rehearsal and before any evaluation data. Frozen at
git tag `eval-v1`. The analysis is `bench/analyze_eval.py` at that tag. Changes after the
freeze are listed at the bottom with the reason, and results from before a change are
reported as such.

## Question

Does the agent find more planted patterns than the fixed survey, at the same false-claim
rate? If not, the product is the survey plus controls, and the model only writes reports.

## Data

Table benchmark (`table_plants.py`, criteria `table_criteria.py` incl. changes 1-2).
Only datasets the rehearsal did not touch: plant replicates 3-9 (7 per plant and strength,
210 datasets) and noise replicates 6-39 (34 per noise plant, 102 datasets), 312 in total.
Replicates 0-2 and noise 0-5 were used for rehearsal and for the claim-mapping fixes, so
they are excluded.

## Arms

| tag | arm | runs |
|---|---|---|
| `table_run2` (already run) | fixed survey | 1 (deterministic) |
| `eval_agent_r1`, `_r2`, `_r3` | agent, `claude-sonnet-5-5`, effort medium, focused budget 20 | 3 repeats |
| `eval_placebo_r1` | agent shown random scores | 1 |
| `eval_backbone_r1` | model with the data description and no tools | 1 |

Repeats use the same data, split and shuffle seeds; they measure the model's run-to-run
variation. The survey's detector code is unchanged since `table_run2` (one null description string
changed), so `table_run2` serves as the survey arm, rescored with the current mapping.

## Outcomes

Per dataset: detected (target claim, see criteria), any false claim.

1. **Primary: gain over the survey.** For each agent repeat, on the 210 plant datasets:
   gain = detected by the agent and not the survey, loss = the reverse. Exact two-sided
   McNemar test on (gain, loss). The agent is said to find more if gain > loss in all three
   repeats and the McNemar p < 0.05 in repeat 1.
2. **False claims.** Datasets with any confirmed false claim, per arm, out of 312, and noise
   false alarms out of 102. "Same false-claim rate" means at most 3 of 312 (1 %) per agent
   repeat. If the agent exceeds that, outcome 1 does not count as a win.
3. **Placebo.** Gain over the survey for the placebo run against agent repeat 1, and exact
   McNemar between agent r1 and placebo on the 210 plant datasets. Expected if the agent's
   choices use the scores: placebo gain smaller than agent gain.
4. **Backbone only.** Detected and false-claim counts.
5. Per plant and strength tables for every arm, cost per arm, errors per arm.

Errors (a run that raises) count as not detected and no false claim, and are reported. A run
that stops early is resumed with `--resume`; that is not a change.

## Cost

About $0.035 per agent or placebo run, $0.003 per backbone run: 4 x 312 x 0.035 + 312 x
0.003, about $45.

## Changes after the freeze

1. 2026-12-11, during the evaluation. Bug fix in data handling, no change to outcomes,
   arms or scoring. The runner stored the backbone model's claims in a `claims` field that
   `score_dataset()` also writes; resuming the finished `eval_backbone_r1` arm overwrote the
   model's claims with the scorer's claim-kind names. The model's answers were intact in each
   run's `trace.jsonl`; all 312 were rebuilt from there into a new `model_claims` field (the
   damaged file is kept as `results.jsonl.bak_before_claims_repair`). The runner and
   `analyze_eval.py` now read `model_claims` (falling back to the trace). No model call was
   repeated. The bug did not touch agent or placebo rows, which keep their specs separately.
