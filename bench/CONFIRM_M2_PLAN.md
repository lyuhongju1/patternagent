# Second-model replication of the confirmatory study, frozen at tag `confirm-m2-v1`

Written 2026-12-14, for a second-model run on the 22 confirmatory tables
(about $10-20). Frozen before any replication run. Changes after the freeze are listed at the
bottom.

## Question

Do the confirmatory results hold for a model from another developer, with open weights?
- Does the same agent, run on another model, report false patterns without the check and
  none with it?
- Does it still find as many documented relationships as the ten-claim standard script?

## Model

`deepseek/deepseek-v4-pro-0813` through OpenRouter: open weights
(`deepseek-ai/DeepSeek-V4-Pro-0813`), a dated snapshot, tool calling, reasoning effort
`medium`.
- **Why this model.** It is from another developer and has open weights, so the run can be
  repeated without any one vendor's API. It is a pro-tier model, not a small one, and it is
  cheap ($0.55 in and $2.00 out per million tokens).
- **Rejected alternatives.** A second Anthropic model does not answer the single-vendor
  question. Closed models of other vendors are not reproducible from weights. Small local
  models handle the 30-test tool loop poorly.

## What is identical to `confirm-v1`

The 22 tables, raw hashes, null controls, splits (seed 0), cached screens, prompts, tools,
focused budget (30), at most 10 nominations, the held-out check (alpha 0.01 / k, valid
permutation p), scoring (`bench/run_confirm.py` job, unchanged) and the analysis functions
(`bench/analyze_confirm.py` `found_sets`, `primaries`, unchanged).

## What differs

- The client: `src/patternagent/agent/openrouter_client.py` translates the loop's calls to
  OpenRouter's chat API and back. Prompt-cache settings have no counterpart and are dropped;
  effort maps to OpenRouter's reasoning effort. OpenRouter picks the serving provider; the
  provider is recorded with every call.
- Arms: agent x3 on every table and every null control (132 runs), agent_unchecked x1 on
  every null control (22 runs). No names-hidden arm. The standard script uses no model, so
  its `confirm-v1` runs are reused.

Smoke test before the freeze (penguins, a pilot table, not in the 22): 15 calls, 30 focused
tests, 3 nominations, 2 confirmed, 4 of 5 known findings, $0.125, 248 s.

## Outcomes (preregistered)

Primary, Holm over the two at one-sided 5%, computed by the `confirm-v1` code:
- **R1 safety.** Null-control runs with any false claim, agent (66 runs) against
  agent_unchecked (22 runs), Fisher test. Reported with it, as in the paper: the
  same count by table (22 against 22), because runs on a table share its data and split.
- **R2 not worse than standard statistics.** Agent (2 of 3 runs) against the ten-claim
  standard script over the 71 relationships, Tango score test, margin 15 points.

Secondary and descriptive: single-run recall; claims per run; the second model against the
`confirm-v1` agent over the 71 relationships (sign test, two-sided); the second model against
the uncapped script; false claims per arm.

Readings fixed now:
- R1 rejected: the check's protection does not depend on the model. This is expected by the
  proposition for the checked arm; the unchecked arm tests whether the second model also
  invents patterns.
- R1 not rejected because the unchecked second model makes few false claims: reported as such;
  the safety claim then rests on the proposition and on the first model.
- A false-claim rate of the checked agent clearly above 1% would mean a fault in the adapter
  to be found before anything else.
- R2 rejected: recall at the claim budget does not depend on the model. Not rejected: the
  paper says recall depends on the model and the guarantee does not.

## Cost

About $0.125 per run in the smoke test, so about $19 for 154 runs. The runner stops if spend
passes $30. Two workers.

## Changes after the freeze

(none yet)
