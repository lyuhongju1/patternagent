# Benchmark results

## Sequence, fixed survey (step 3), run1

Criteria as frozen in CRITERIA.md, 10 replicates
per (plant, strength), 40 per noise plant, n = 4000. Raw rows: bench/results/run1/ (not in git).

```
False alarms on noise (any confirmed claim)
  noise_gauss  0/40
  noise_t3     0/40
  noise_ints   0/40

plant      strength  detected   false  false kinds
periodic       0.10     0/10     0/10  
periodic       0.20     0/10     0/10  
periodic       0.30     4/10     0/10  
periodic       0.50     9/10     0/10  
periodic       0.80    10/10     0/10  
ar1            0.05     0/10     0/10  
ar1            0.10     0/10     0/10  
ar1            0.15     0/10     0/10  
ar1            0.20     3/10     0/10  
ar1            0.30    10/10     0/10  
arch1          0.10     0/10     0/10  
arch1          0.20     0/10     0/10  
arch1          0.30     2/10     0/10  
arch1          0.50     8/10     0/10  
arch1          0.70    10/10     0/10  
levels         0.10     0/10     0/10  
levels         0.20     0/10     0/10  
levels         0.30     1/10     0/10  
levels         0.50     6/10     0/10  
levels         0.80     8/10     0/10  
```

Reading. No false alarms on 120 noise datasets and no false claims on any plant, so the
survey is, if anything, conservative (two Bonferroni stages plus the coder factor). Red noise
(ar1) never produced a period or nonlinearity claim. Detection reaches 80-100 % at periodic
amplitude 0.5, ar1 rho 0.3, arch1 alpha 0.5-0.7; level shifts are the weakest (8/10 at 0.8).


## Table, fixed survey (step 4), run1: detector defect found

Criteria frozen at tag `table-criteria-v1` (CRITERIA_TABLE.md),
10 replicates per (plant, strength), 40 per noise plant, n = 2000 rows, six columns.

```
False alarms on noise (any confirmed claim)
  noise_mixed    0/40
  noise_missing  0/40
  noise_lumpy    0/40

plant      strength  detected   false  false kinds
linear         0.05     0/10     0/10  
linear         0.10     0/10     0/10  
linear         0.15     0/10     0/10  
linear         0.20     0/10     0/10  
linear         0.30     4/10     0/10  
nonmono        0.10     0/10     0/10  
nonmono        0.20     0/10     0/10  
nonmono        0.30     1/10     0/10  
nonmono        0.50     2/10     0/10  
nonmono        0.80    10/10     0/10  
catmean        0.05     0/10     0/10  
catmean        0.10     0/10     0/10  
catmean        0.20     1/10     0/10  
catmean        0.30     1/10     0/10  
catmean        0.50    10/10     0/10  
groups         0.20     0/10     0/10  
groups         0.30     0/10     0/10  
groups         0.50     0/10     0/10  
groups         0.80     4/10     0/10  
groups         1.20     6/10     0/10  
xor            0.30     0/10     0/10  
xor            0.50     0/10     0/10  
xor            0.80     1/10     0/10  
xor            1.20     2/10     0/10  
xor            2.00     3/10     0/10  
drift          0.25     0/10     0/10  
drift          0.50     0/10     0/10  
drift          1.00     0/10     0/10  
drift          1.50     9/10     4/10  grouping
drift          2.00     9/10     5/10  grouping
```

Reading. No false alarms on 120 noise datasets, including missing cells and lumpy marginals.
The drift plant exposed a defect: 9 of 20 datasets at strengths 1.5 and 2 confirmed a false
"grouping" claim. The cluster test's null destroyed the kept columns' row order while the
transform kept it, so a row trend scored as a link. The pair test had the same flaw for tied
keys (on a drift example, p = 8.7e-6 with the old null, 1 with the new). Fixed at tag
`table-detector-v2` (change 1 in CRITERIA_TABLE.md); these numbers are kept as the record of
the defective detector. Weak spots of the battery, by design: xor (no two-key sort; 3/10 even
at the largest strength) and linear correlation (4/10 at r = 0.3, where the sequence-style
coding of one sorted column is less sensitive than a correlation test).


## Table, fixed survey (step 4), run2: fixed detector

Tag `table-detector-v2`, same plants, strengths, seeds and criteria as
run1.

```
False alarms on noise (any confirmed claim)
  noise_mixed    0/40
  noise_missing  0/40
  noise_lumpy    0/40

plant      strength  detected   false  false kinds
linear         0.05     0/10     0/10  
linear         0.10     0/10     0/10  
linear         0.15     0/10     0/10  
linear         0.20     0/10     0/10  
linear         0.30     4/10     0/10  
nonmono        0.10     0/10     0/10  
nonmono        0.20     0/10     0/10  
nonmono        0.30     1/10     0/10  
nonmono        0.50     3/10     0/10  
nonmono        0.80    10/10     0/10  
catmean        0.05     0/10     0/10  
catmean        0.10     0/10     0/10  
catmean        0.20     0/10     0/10  
catmean        0.30     1/10     0/10  
catmean        0.50    10/10     0/10  
groups         0.20     0/10     0/10  
groups         0.30     0/10     0/10  
groups         0.50     0/10     0/10  
groups         0.80     4/10     0/10  
groups         1.20     6/10     0/10  
xor            0.30     0/10     0/10  
xor            0.50     0/10     0/10  
xor            0.80     1/10     0/10  
xor            1.20     4/10     0/10  
xor            2.00     2/10     0/10  
drift          0.25     0/10     0/10  
drift          0.50     0/10     0/10  
drift          1.00     0/10     0/10  
drift          1.50     9/10     0/10  
drift          2.00     9/10     0/10  
```

Reading. No false claims on any of 420 datasets (run1: 9 on drift). Detection is unchanged
within noise, so the fix removed the false links at no cost in sensitivity.
Gaps the agent's focused search should close if it adds anything: xor (two-key structure),
linear correlation below r = 0.3, groups below shift 0.8.

## Agent path plumbing check (fake model, no API)

`bench/run_agent_bench.py fake_agent_check --arm agent --fake`, 108 datasets (3 per plant and
strength, 6 per noise plant). The stand-in model ends every phase without running tests, so
the agent's confirmed set must equal the fixed survey's. Result: identical on 108 of 108
datasets, no errors. The split, threshold, confirmation and report paths match the survey.


## First live agent run

2026-12-10, `claude-sonnet-5-5`,
effort medium, focused budget 20. Dataset: xor plant, strength 1.2, replicate 0 (seed
3751240310), one the fixed survey missed in run2. Run folder `bench/results/live/` (not in git).

The agent ran 6 focused tests (all cluster splits aimed at g3), confirmed one finding,
F30 `cluster(k=4, on=[g1, g2], keep=[g3]) | permute_columns(g1, g2)`, held-out z = 24.4, and
described it correctly as g3 depending on g1 and g2 jointly and on neither alone. Scored by
the frozen table criteria: detected, no false claims. Four candidates failed held-out
confirmation, including a chance survey hit (S13). One tool error (a scoping hypothesis
that quoted numbers from the data description, rejected by the integrity check; the model
rewrote it). Cost $0.053 (7 calls, 2.9k output tokens, mostly cache reads).

This is a single rehearsal run, not an evaluation result.


## Rehearsal of the three arms (before the step-7 freeze)

Table plants, 3 per (plant, strength), 6 per noise plant, `claude-sonnet-5-5`, effort medium.
Scored with the current claim mapping (CRITERIA_TABLE change 2).
Rehearsal data, collected before the evaluation is frozen; not the evaluation.

| arm | datasets | detected (xor) | datasets with a false claim | errors | cost |
|---|---|---|---|---|---|
| fixed survey (table_run2, same datasets) | 108 | 20 (1/15) | 0 | 0 | $0 |
| agent | 108 | 28 (6/15) | 0 | 0 | $3.83 |
| backbone only (no tools) | 108 | 0 | 20 | 0 | $0.28 |
| placebo | 108 | 20 (1/15) | 0 | 0 | $3.56 |

Reading. The agent adds detections where the battery is blind (xor 6/15 against 1/15, one
more each in nonmono and groups) with no false claims and no noise false alarms. The model
without tools detects nothing and makes false claims on 20 of 108 datasets, so the tools,
not the model's prior, carry the result. The placebo cannot systematically add real detections,
because candidates are chosen by code from real scores, though its extra focused tests raise
the exploration Bonferroni count and can drop a borderline survey hit (as happened once to
agent r3 in step 7); what counts is the extra detections.
The placebo agent added none (gain 0, against 8 for the agent; McNemar agent vs placebo
p = 0.008), so the agent's extra findings come from reading the real scores. Triage done during the
rehearsal: claim mapping by meaning, `select` as a row-order claim, missing tool fields
returned as errors, numbers allowed in internal phase hypotheses.

Step-7 plan frozen after this rehearsal: `bench/EVAL_PLAN.md`, analysis `bench/analyze_eval.py`,
tag `eval-v1`. The evaluation uses only datasets the rehearsal did not touch.

## Step 7. Preregistered evaluation (eval-v1)

312 untouched table datasets (210 planted, 102 noise), plan `bench/EVAL_PLAN.md` (tag `eval-v1`),
analysis `bench/analyze_eval.py`, full output `bench/results/eval_analysis.txt`.
`claude-sonnet-5-5`, effort medium. One logged change after the freeze (EVAL_PLAN change 1, a
data-handling fix for the backbone arm's stored claims; no model call repeated).

| arm | detected (of 210) | gain / loss vs survey | McNemar p | datasets with a false claim | noise false alarms | errors | cost |
|---|---|---|---|---|---|---|---|
| fixed survey (table_run2) | 44 | | | 0 | 0 | 0 | $0 |
| agent r1 | 61 | 17 / 0 | 1.5e-5 | 3 | 0 | 0 | $9.80 |
| agent r2 | 57 | 13 / 0 | 2.4e-4 | 2 | 0 | 0 | $9.82 |
| agent r3 | 59 | 16 / 1 | 2.8e-4 | 3 | 0 | 0 | $9.81 |
| placebo r1 | 44 | 0 / 0 | 1 | 0 | 0 | 0 | $9.98 |
| backbone only r1 | 0 | | | 62 | 25 | 0 | $0.80 |

Preregistered verdict (outcome 1): met. The agent gained over the survey in all three repeats,
p < 0.05 in r1, and stayed within the 3/312 false-claim limit in every repeat (at the limit in
r1 and r3). Agent r1 against placebo: 17 agent-only detections, 0 placebo-only, p = 1.5e-5.
Total cost $50.21.

Where the gains are: groups 0.8 and 1.2, nonmono 0.5, linear 0.3, drift 1.5 and 2.0, and a
few xor cells (per-cell table in `eval_analysis.txt`).

Post hoc reading of the false claims (not part of the preregistered analysis). All 8
false-claim datasets across the three agent repeats are nonmono or groups plants, and every
flagged test is a multi-step chain (`select` then `sort_by`, sometimes with a shuffle on the
keep side or two sort keys) whose columns are all planted columns. The frozen claim mapping
cannot assign such chains a meaning and counts them as "other", hence false. None involves a
column outside the planted structure and none occurs on a noise dataset. Under a mapping that
accepts a claim when every column it involves is planted, the agent's false-claim count would
be 0 in all repeats; this is a sensitivity reading and the frozen numbers above stand. The
mapping for future benchmarks should be fixed before their freeze.

The one loss (agent r3, nonmono 0.5 rep 8): the survey's candidate was not confirmed in the
agent run, since the agent's extra tests raise the Bonferroni count for every candidate.

## WP2. Agent against stronger baselines (compare-v2)

Plan `bench/COMPARE_PLAN.md` (tag `compare-v2`, change 1 = exact early stopping), analysis
`bench/analyze_compare.py`, full output `bench/results/compare_analysis.txt`. Same 312
evaluation datasets, split and confirmation rule as `eval-v1`. Ran 2026-12-11 on
one machine (6 workers). No API cost.

| arm | detected (frozen) | detected (loose) | false-claim datasets | noise FA | tests per dataset | CPU s per dataset |
|---|---|---|---|---|---|---|
| survey (table_run2) | 44 | 51 | 0 | 0 | 26 | 10.5 |
| agent r1 / r2 / r3 | 61 / 57 / 59 | 62 / 61 / 62 | 3 / 2 / 3 | 0 | 28 (median) | 18-31 + API |
| exhaustive battery | **84** | 84 | 0 | 0 | 263 | 25.6 |
| linear (canonical) correlation | 74 | 96 | 0 | 0 | 21 | 0.0 |
| rank correlation | 73 | 92 | 1 | 0 | 21 | 0.1 |
| distance correlation | 90 | **112** | 1 | 0 | 21 | 4.5 |
| HSIC | 83 | 104 | 1 | 0 | 21 | 6.2 |
| mutual information (KSG) | 46 | 60 | 0 | 0 | 21 | 4.2 |

P1 (primary), agent against exhaustive battery, frozen detection, 210 plant datasets:
r1 agent-only 1, exhaustive-only 24, p = 1.6e-6; r2 1 vs 28, p = 1.1e-7; r3 1 vs 26,
p = 4.2e-7. Exhaustive false-claim datasets 0/312. **Preregistered reading: the exhaustive
battery matches or beats the agent.** The agent's gain over the survey in `eval-v1` is more
than matched by a larger fixed battery with the same score and the same error control.

S2, agent r1 against screens (loose detection, Holm): every screen except MI beats the agent
(linear 23 vs 57, rank 23 vs 53, dcor 9 vs 59, HSIC 9 vs 51, all Holm p < 0.002); MI 12 vs 10,
p = 0.83.

Reading.
- Pairwise links: standard dependence statistics are far more sensitive than the compression
  score. Linear correlation detects linear plants at strength 0.1-0.2 (4-7 of 7) where every
  compression-based arm detects none; dcor and HSIC detect nonmono from 0.2-0.3; screens find
  catmean at 0.2 (7/7) where compression arms find 0; drift (row order) from 0.5.
- Joint structure: screens cannot make grouping claims (groups and xor strict detection 0;
  groups loose up to 7/7 through pairwise links). The exhaustive battery finds xor 7/7 from
  strength 0.8 and groups 7/7 from 0.8, against 2-4/7 and 5-7/7 for the agent.
- Why the agent falls short: it used a median of **2 of its 20 focused tests** (mean 2.4,
  max 8-11; 0 in 9-15 datasets per repeat). Its gain came from a couple of targeted tests;
  the battery wins by covering the space.
- Cost: the exhaustive battery takes 26 CPU seconds per dataset, so "fewer tests" is not a
  practical advantage for the agent at this size (six columns).
- Screen false claims: rank and dcor both confirmed g2-g3 on catmean 0.05 rep 4 (not planted;
  same dataset, so probably a chance correlation that also passed the held-out check under the
  Gaussian-tail rule); HSIC confirmed row order on groups 0.2 rep 3. Re-checked with the
  finite-sample valid rule: rank g2-g3 still confirmed (exact p = 0.00998 against
  0.01, a held-out fluke of the size alpha allows); dcor g2-g3 and HSIC row order not
  confirmed (p >= 0.012), so two of the three were Gaussian-tail artifacts.

Consequence for the paper: the planned claim "the agent finds more than a
fixed battery" does not hold on this benchmark.

## Sensitivity. `eval-v1` held-out confirmation redone with finite-sample valid p-values

Script `bench/reconfirm_exact.py` ran 2026-12-11, CPU
only. Same candidates as `eval-v1` (read from each run's ledger), same held-out parts (checked
by size and by each coder's real code length), confirmation by Monte Carlo permutation p for
both coders with a Bonferroni factor of 2, B = max(500, ceil(4k / alpha)), exact early stop.
The survey arm reruns `run_survey` with the exact rule.

| arm | detected, Gaussian-tail rule -> exact rule | false-claim datasets | noise false alarms |
|---|---|---|---|
| survey | 44 -> 47 | 0 -> 0 | 0 |
| agent r1 | 61 -> 66 | 3 -> 3 | 0 |
| agent r2 | 57 -> 63 | 2 -> 2 | 0 |
| agent r3 | 59 -> 67 | 3 -> 3 | 0 |
| placebo r1 | 44 -> 47 | 0 -> 0 | 0 |

Outcome 1 recomputed with both arms under the exact rule: r1 gain 20 / loss 1, McNemar
p = 2.1e-5; r2 17 / 1, p = 1.5e-4; r3 20 / 0, p = 1.9e-6; placebo 0 / 0.

Reading. The preregistered verdict does not depend on the Gaussian tail: under the valid rule
every agent repeat still beats the survey, the placebo still gains nothing, false claims are
unchanged and noise stays clean. The exact rule is slightly more powerful here (3-8 more
detections per arm), because with at least 500 shuffles a strong pattern reaches p = 1/(B+1)
instead of relying on a tail extrapolated from 64. The paper can state Proposition 1 for the
exact rule and report `eval-v1` under both.

## WP3. The held-out guarantee under data dredging (`wp3-v1`)

Plan `bench/WP3_PLAN.md` (tag `wp3-v1`). Ran 2026-12-11,
6 workers, CPU only, about 40 s per dataset. 300 noise datasets (noise_mixed, noise_missing,
noise_lumpy, reps 100-199). The dredger looks at a median of 278 tests on the exploration part
and reports 46 of them (26 survey tests plus the 20 best of the rest).

| rule | datasets with a claim | 95 % CI |
|---|---|---|
| A no held-out, count only reported tests | 76/300 (25.3 %) | 20.5-30.7 % |
| B no held-out, count every test looked at | 38/300 (12.7 %) | 9.1-17.0 % |
| C held-out, current rule (Gaussian tail) | 1/300 (0.3 %) | 0.0-1.8 % |
| D held-out, finite-sample valid rule | 1/300 (0.3 %) | 0.0-1.8 % |
| A1 report only the best test, no held-out | 285/300 (95.0 %) | 91.9-97.2 % |
| C1 best test, held-out current rule | 3/300 (1.0 %) | 0.2-2.9 % |
| D1 best test, held-out finite-sample rule (primary) | 2/300 (0.7 %) | 0.1-2.4 % |

By noise type: noise_mixed A 31, B 12, C 1, D 1, A1 94, C1 2, D1 1 (of 100); noise_missing
A 21, B 11, C 0, D 0, A1 97, C1 0, D1 0; noise_lumpy A 24, B 15, C 0, D 0, A1 94, C1 1, D1 1.
The held-out false claims: noise_mixed rep 199 (a k=2 clustering on cat, g3, logn; C, D, C1
and D1), noise_mixed rep 139 (a two-key sort; C1 only), noise_lumpy rep 122 (a k=4 clustering;
C1 and D1).

Readings fixed in the plan:
- D1 = 0.7 % (upper end 2.4 %) and D = 0.3 %: at or below alpha = 1 %, **as the guarantee
  predicts**. No sign of an implementation fault.
- C and C1 are close to D and D1 (one extra C1 claim in 300): the Gaussian-tail rule used in
  `eval-v1` and `compare-v2` was not anti-conservative in practice on noise.
- A1 = 95 % and A = 25 %: an unconstrained search reports false patterns on most noise
  datasets. Honest counting of every test looked at (B) still leaves 12.7 %, because the
  dredger's 64-shuffle Gaussian tails at exploration are not exact. **The held-out check, not
  the search policy or honest counting, is what controls false claims.**


## Wide-table evaluation (`wide-v1`), 2026-12-11

Plan `bench/WIDE_PLAN.md` (tag `wide-v1`). Ran 2026-12-11; agent r1 cost $20.32. 210
datasets (150 plant, 60 noise), 40 columns, 2000 rows. 0 errors in every arm. Full output in
`bench/results/wide_analysis.txt`.

| arm | detected (of 150) | loose | joint | datasets with a false claim (95 % CI) | cost |
|---|---|---|---|---|---|
| agent r1 | 66 | 69 | 11 | 1/210 (0.0-2.6 %) | $20.32 |
| fixed (top 10) | 56 | 70 | 0 | 0/210 (0.0-1.7 %) | $0 |
| **fixed_triangle (primary comparator)** | **68** | 70 | 12 | 0/210 | $0 |
| fixed_screen | 56 | 70 | 0 | 0/210 | $0 |
| screen_bonf | 57 | 71 | 0 | 0/210 | $0 |
| survey | 0 | 0 | 0 | 0/210 | $0 |

**P1 (primary), agent vs fixed_triangle:** agent-only 2, triangle-only 4, exact McNemar
p = 0.688. Preregistered reading: *the triangle script finds at least as many; the agent's
gains are reproduced by a script.* Loose detection: 2 vs 3, p = 1.

Secondary (Holm over four): agent vs fixed 13 vs 3 (p = 0.021, Holm 0.064); vs fixed_screen
13 vs 3 (same); vs screen_bonf 13 vs 4 (p = 0.049, Holm 0.064); vs survey 66 vs 0
(Holm 1.1e-19). The agent's edge over the plain top-10 rules is almost entirely the groups
plant (agent 11/25 vs 0/25), where the joint three-column test is needed; the triangle script
runs that test mechanically and gets 12/25.

Per plant: the arms agree within one or two datasets on catmean, drift, linear and nonmono;
xor is 0/25 for every arm (no pairwise or triangle dcor signal at these strengths); the
survey arm finds nothing, since its 45 tests cover only a few of the 820 pairs.

The agent used a median of 14 focused tests (max 28 of 30). Of 986 nominations, 754 came from
the screen list and 232 from its own focused tests.

**The one false claim is a scoring artifact.** catmean 0.5 rep 3: the agent confirmed
`sort_by(c02) | permute_column(c32)`, which is the planted c02-c32 link written as a
compression test. The frozen claim mapping (`claim_of` in `table_criteria`) reads a sort plus
a permutation of a *different* column as an "other" claim, not as a link, so it is scored as
false and not detected. Under the frozen rules the numbers above stand. Read as a link, the
agent would have 67 detected and 0 false-claim datasets; P1 stays non-significant either way.
The mapping will treat this form as a link in `wide-v2` (fixed before the freeze).

**Decisions following the plan:**
- Agent r2 is **skipped** under WIDE_PLAN change 1 (r1 did not beat fixed_triangle and was not
  ahead by 5 or more). The ~$21 goes to `wide-v2`.
- Paper reading: in wide tables, with these six plant kinds, the agent's search is matched by a
  simple scripted rule that uses the same tests. The control layer (held-out confirmation)
  keeps false claims at 0-1 of 210 for every arm. Any claim that the agent adds value has to
  come from plants a script cannot enumerate (`wide-v2`: tree-hard algebraic plants, derived
  features), against a GBDT baseline and a names ablation.

## WP3 addendum (`wp3-add-v1`), 2026-12-11 to 12-12 (CPU only)

The same dredger on the same 300 noise datasets, on all rows with no held-out part
(`bench/WP3_PLAN.md`, change 1).
- A1, best test with the Gaussian tail: 281 of 300 with a false claim (93.7%).
- A1v, best test with a valid permutation p at alpha: 168 of 300 (56.0%, CI 50.2-61.7%).
- Bv, Bonferroni over every test looked at (median 278), valid p: 2 of 300 (0.7%, CI
  0.1-2.4%); median 7,523 shuffles per dataset, max 170,555.
Reading as fixed in the plan: valid p-values alone do not protect a search that reports its
best test; honest counting of every test looked at does, at a large cost in shuffles, and
needs a list that a model-driven search cannot supply.

## Agent without the check (`unchecked-v1`), 2026-12-11 to 12-12

The `wide-v1` agent with the held-out check removed, on 90 `wide-v1` datasets
(`bench/UNCHECKED_PLAN.md`), paired with the checked `wide-v1` r1 runs. 0 errors, $10.14.
- Datasets with a false claim: unchecked 41 of 90, checked 0 of 90; exact McNemar p = 9e-13.
  Noise datasets alone: 26 of 60 against 0 of 60 (p = 3e-8).
- False claims in all: 49 unchecked, 0 checked.
- Planted datasets (30): planted link found 15 unchecked, 13 checked, so the check cost 2
  detections here.
Reading as fixed in the plan: unchecked clearly above checked; showcase 1 holds for the agent
itself.

## Real tables (`real-v1`), 2026-12-11

Six public tables (`bench/REAL_PLAN.md`), 26 known findings written by the author.
- agent (with the check): 55 of 78 known findings over 18 runs (71%); 0 of 18 null-control
  runs with a false claim (upper 95% bound 19%).
- fixed_triangle script: 12 of 26 (46%); 0 of 6 null runs with a false claim.
- agent without the check, null controls only: 15 of 18 runs with a false claim, 41 false
  claims in all.
Paired by known finding (agent counted when 2 of 3 runs find it): agent only 10, script only
4, both 8, neither 4; sign test p = 0.18. Descriptive only; `real-v1` set no test for it.

## Replay of "correct for every test looked at", 2026-12-12 (free, no API)

Each agent run's own nominated tests re-judged on the full data at alpha / m, where m counts
every test the run looked at (survey, screen and focused), with finite-sample valid p-values
(`bench/replay_bonf.py`, `replay_bonf_wide.py`, `replay_bonf_wide_exact.py`). A replay of
the same picks, not a fresh agent.
- Real tables (36 runs, median m = 119): known findings 55 of 78 under either guard; claims
  67 (held-out) vs 68; null runs with a claim 0 of 18 under both. A tie.
- Wide synthetic tables (210 runs): planted links detected 66 of 150 (held-out) vs 76
  (correct for all); only correct-for-all 10, only held-out 0, exact McNemar p = 0.002.
  Planted datasets with a false claim 1 vs 2; noise datasets 0 vs 0. Twenty-one borderline
  claims were rechecked with exact p-values and none held.
Reading: with the same picks, the full table at alpha / m has more power than 30% held-out
rows at alpha / k, at about the same error. The check's advantage is that it needs no list of
everything looked at, which a free-form agent cannot supply.

## Comparator for the confirmatory study, chosen on the pilot (2026-12-12)

On the six `real-v1` tables: standard statistics on the full table with Bonferroni over all
pairs (`bench/standard_script.py`) found 26 of 26 known findings with 0 claims on nulls; cut
to 10 claims per table, 19 of 26. The agent (2 of 3 runs) found 18; paired against the
10-claim script, agent only 5, script only 6. The confirmatory primaries were therefore set
to safety and non-inferiority (`bench/CONFIRM_PLAN.md`, tag `confirm-v1`). Run started
2026-12-12 (`bench/results/confirm_v1`).

## Confirmatory study (`confirm-v1`), 2026-12-12

Twenty-two new public tables, 71 known relationships with outside sources
(`bench/CONFIRM_PLAN.md`). 330 jobs, 0 errors, $16.09. A relationship counts as found by an
agent arm when 2 of its 3 runs find it.

**Primary outcomes (Holm, both rejected):**
- P1 safety. Null-control runs with a false claim: agent 0 of 66 (upper 95% bound 5%) against
  agent without the check 21 of 22 (50 false claims); Fisher one-sided p = 2e-19.
- P2 not worse than standard statistics at the same claim budget. Agent 41 of 71, 10-claim
  standard script 40 of 71; agent only 9, script only 8; Tango z = 2.62, p = 0.004 against a
  15-point margin. (Corrected statistic; change 1 in the plan.)

**Secondary:**
- "Agent finds more" (the draft's test): against the 10-claim script, sign p = 0.50, not
  supported; against the uncapped script (63 of 71, 1187 claims over 22 tables), the script
  finds far more (script only 23, agent only 1).
- Names hidden: 33 of 71 against 41 with names (names-only 13, hidden-only 5, one-sided sign
  p = 0.048). Part of the agent's recall comes from names and labels.
- Null controls: agent with names hidden 2 of 66 runs (one chance event: all three runs on
  earnings nominated `dcor(c03, c06, c13 ; c11)` on the same held-out rows; two nominated it
  alone and confirmed it at p 0.008 against 0.01, the third nominated two tests and missed
  0.005 with p 0.006; corrected 2026-12-16); standard
  script 3 of 22 tables (4 false claims, from chi-square and Kruskal-Wallis approximations
  with sparse categories: mushroom, county state, default).
- Definitional pairs found: agent 14, names hidden 17, script 14 (secondary only).

## Replay of "correct for every test looked at" on `confirm-v1` (free, no API)

The same picks from the 264 confirmatory agent runs, re-judged on the full data at alpha / m
(median m = 128 tests looked at), with valid p-values (`bench/replay_bonf_confirm.py`).
- agent: known relationships per run 124 of 213 (held-out) vs 126 (correct for all); claims
  on real tables 235 vs 248; null runs with a claim 0 vs 0.
- agent with names hidden: 98 vs 100 of 213; claims 262 vs 271; null runs with a claim 2 vs 2.
Reading: on real tables the two guards are nearly tied, as on `real-v1`. The full-data rule's
power edge seen on the wide synthetic tables (76 vs 66) does not appear here.

## Second-model replication (`confirm-m2-v1`, `bench/CONFIRM_M2_PLAN.md`)

`deepseek/deepseek-v4-pro-0813` (open weights) through OpenRouter, reasoning effort medium, on
the same 22 tables, controls, splits, prompts, tools and check as `confirm-v1`; the standard
script's `confirm-v1` runs are reused (no model). 154 runs, 2026-12-14, 0 errors,
$11.57 (`bench/analyze_confirm_m2.py`).

**Primary outcomes (Holm, both rejected):**
- R1 safety. Null-control runs with a false claim: agent 0 of 66 against agent without the
  check 22 of 22 (67 false claims); Fisher one-sided p = 3e-21. By table: 0 of 22 (upper 95%
  bound 15%) against 22 of 22, one-sided McNemar p = 2.4e-7 (corrected 2026-12-16).
- R2 not worse than standard statistics. Agent 40 of 71, ten-claim script 40 of 71
  (discordant 7 and 7); Tango z = 2.57, p = 0.005 against the 15-point margin.

**Secondary and descriptive:**
- Single-run recall 122 of 213 chances (57%; first model 124). Confirmed claims on real
  tables 92 per run-set (first model 78).
- Against the first model's agent: 40 vs 41 of 71, second only 5, first only 6, two-sided sign
  p = 1.0.
- Against the uncapped script: agent only 1, script only 24 (as with the first model).

Reading (as fixed in the plan): the check's protection does not depend on the model, the
second model also invents patterns without it (every shuffled table), and recall at the claim
budget is nearly the same for both models.

## Pairwise rescoring of the confirmatory runs (post hoc, `bench/rescore_pairwise.py`)

Added 2026-12-14. The preregistered rule credits a documented pair when
a confirmed test puts its two columns on opposite sides; 101 of the 124 single-run credits
(each credit counted once, from the first confirmed test that gives it; corrected 2026-12-17
from an earlier 110 of 133, which did not match the 124 single-run credits) of the
`confirm-v1` agent came from tests of one column on two or three others, which show dependence
on the set, not on each member. Counting only one-on-one tests as they stood gives 9 of 71
(second model 14). The rescoring retests each predictor of such a test alone on the same run's
held-out rows at alpha / (k m) (B = max(500, 2 k m / alpha)), so each nomination still spends
at most alpha / k and the held-out bound holds for the pairwise claims. 396 agent runs, CPU only.
- `confirm-v1` agent 37 of 71 (2 of 3 runs; single-run 111 of 213) against the ten-claim script
  40: agent only 8, script only 11, sign p = 0.65; Tango z = 1.70, p = 0.044 (margin 15);
  bootstrap over tables, one-sided 95% lower bound -17.4 points.
- second model 36 of 71 (single-run 108): agent only 6, script only 10, sign p = 0.45; Tango
  p = 0.055; bootstrap lower bound -16.4 points.
- names hidden 29 of 71 (single-run 87).
- null controls: no pairwise false claim in any agent arm (0 of 66 runs each, the names-hidden
  arm included).
- for comparison, under the preregistered rule the bootstrap lower bounds are -10.8 (first
  model) and -10.1 (second); the table-level safety comparison by exact one-sided McNemar test
  gives p = 4.8e-7 (first model, 21 discordant tables) and 2.4e-7 (second, 22).
Reading: strictly scored, the agent comes close to the ten-claim script, but non-inferiority at
15 points is not established once tables are treated as clusters.

## Necessity study, pilot 1 (`necessity-pilot-v1`, `bench/run_necessity_pilot.py`)

Run 2026-12-14. The `confirm-v1` agent (claude-sonnet-5-5, medium effort) on the
shuffled controls of the six widest tables (student, wdbc, mushroom, german, hitters, bank),
shown an unlogged view of the exploration rows (`pairs` or `triples`), 2 runs each: 24 runs,
0 errors, $1.69. Each run was judged by the check and by the full-data Bonferroni replay over
its logged tests.
- `pairs`: 0 of 12 runs with a false claim under the check, 0 of 12 under the log-based
  correction; median m 289.
- `triples`: 0 of 12 and 0 of 12; median m 285.
- The agent nominated 2-4 tests per run, mostly ordinary pairwise or multi-predictor dcor
  tests, alike under both view kinds. No replayed test came near alpha / m (the smallest
  p times m printed by the summary, 0.02, reflects early stopping of clearly null tests, not a
  near miss).
Reading: a null pilot. The agent knew its nominations faced the held-out check, which is not
how a log-based workflow is run. By the plan's rule the design was revised (pilot 2, below).

## Necessity study, pilot 2 (`necessity-pilot-v2`, `bench/run_necessity_pilot2.py`)

Run 2026-12-14. Arm `logbased`: the same agent with no split, shown the same view
kinds computed on all rows and told its findings face a Bonferroni correction over every logged
test. Same six shuffled controls, both kinds, 2 runs each: 24 runs, 0 errors, $1.50. The check
arm is pilot 1.
- `pairs`: 0 of 12 runs with a false claim under the log-based correction (10 tests reported
  in all; median m 283; median 3 focused tests).
- `triples`: 0 of 12 (8 tests reported; median m 284; median 3 focused tests).
- Check arm (pilot 1): 0 of 12 and 0 of 12. Tables with a false claim 0 of 6 under either rule.
- Half the runs reported nothing. The reported tests were weak on all rows (every replayed
  test stopped early, far from alpha / m); the agent ran few focused tests to keep m small but
  did not pick claims from the views' chance leads.
Reading: a second null pilot. By the frozen rule, both pilots are reported, N1 is dropped, and
the paper keeps its framing that the check suffices and needs no log.

## Necessity study, pilot 3 (`necessity-pilot-v3`, `bench/run_necessity_pilot3.py`)

Run 2026-12-15 to 2026-12-16. Shuffled controls of
the 22 confirmatory tables and 12 wider tables (`bench/wide_data.py`); view `dtriples` (the
dcor gain ranking, 50 strongest triples), unlogged; arms `logbased` (no split, Bonferroni over
every logged test on all rows) and `check` (split, held-out check); 9 runs per table and arm.
611 of 612 runs (the $52 cap stopped the last, oml_43764 log-based rep 8), $52.04, 2 failed
check runs on oml_43764 before a fix for untestable held-out pairs (rerun), 0 replay errors.
- `logbased`: 9 of 305 runs with a false claim (one-sided 95% upper bound 5.1%), on 2 of 34
  tables: hitters 7 of 9 runs, `dcor(Hits, HmRun, RBI ; Division)`, replay p 4.2e-5 against
  alpha / m about 4.2e-5 (m 238-241); mariokart 2 of 9 runs,
  `sort_by(cond, keep wheels) | permute_column(cond)`, p 8.6e-5 (m 116-117). Median m 178.
- `check`: 0 of 306 runs (upper bound 1.0%), 0 of 34 tables.
- N1 (preregistered, by table): log-based only 2, check only 0 of 34; exact one-sided McNemar
  p = 0.25, not rejected. Runs, not tables (not preregistered): 9/305 against 0/306, one-sided
  Fisher test p = 0.002; runs on one table share one shuffled copy, so they are not independent.
- Both claimed effects are chance features of the single shuffled copy that the unlogged view
  points toward: the log-based hitters view lists `Division ~ HmRun, RBI` (rank 35 of 50), and
  the mariokart views list several `cond`-`wheels` triples. The check arm, whose view covers
  only the exploration rows, did not nominate these tests (hitters: other Division tests, none
  confirmed).
Reading: neither preregistered reading fits cleanly. The primary test is not significant at
34 tables, yet the log-based correction made false claims on 2 tables where the check made
none, by the mechanism the study was built to probe (an unlogged summary steering the search).

## Fresh-seed rerun of the held-out check (2026-12-17, plan bench/FRESH_SEED_PLAN.md)

The archived held-out shuffles were seeded by hashes of the test and the held-out rows. Every
nomination of the 396 checked runs (confirm-v1 agent and agent_hidden, confirm-m2 agent, real
tables and controls) was retested on its own held-out rows at its own threshold with shuffles
from one master seed drawn from the operating system after the plan and script were frozen
(`bench/reconfirm_fresh.py`; seed in `bench/results/reconfirm_fresh_seed.json`; output
`bench/results/reconfirm_fresh.jsonl`). The script first reproduced 8 archived runs (29 tests)
with the old generator, digit for digit. Amendment 1 switched to the check's own early stopping
before any result was read; 487 tests stopped early and carry a bound, not a p-value.

- 1,257 decisions, 12 changed: 9 confirmed -> not, 3 not -> confirmed, all on real tables,
  each p within a factor of three of its threshold.
- Relationships found (2 of 3 runs): identical sets in every arm. confirm-v1 agent 41/71
  (Tango p 0.0044 against the ten-claim script), agent_hidden 33/71, confirm-m2 agent 40/71
  (Tango p 0.0052). Single-run credits of the confirm-v1 agent unchanged (124 of 213).
- Controls: the same claims as archived. Agent and second model 0/66 runs; agent_hidden 2/66
  runs, both on the earnings control (1 of 22 tables).
- Pairwise rescoring with fresh shuffles: agent 37/71 (Tango p 0.044), second model 36/71
  (p 0.055), agent_hidden 28/71 (archived 29). No pairwise claim on any control.

The archived results stand as the record; the rerun is reported next to them.

## Partial-null controls (2026-12-17, plan bench/PARTIAL_NULL_PLAN.md)

Each confirmatory table with a seeded half of its columns shuffled independently, the rest
intact (`bench/run_partial.py`). 110 jobs, 0 errors, $5.85. A claim is false when its null holds
by construction (shuffled response, only shuffled predictors, or a shuffled permuted set).

- agent with the check: false claims in 0/66 runs (one-sided 95% bound 4.4%), 0/22 tables
  (bound 12.7%); 2.7 confirmed claims per run, 179 unscored; 12 confirmed joint tests mixed a
  shuffled predictor with intact ones.
- agent without the check: 2/22 tables (titanic, a row-order test of a shuffled column;
  credit, a compression test permuting a shuffled column), 2 false claims, 130 unscored.
- standard script: 1/22 tables (mushroom, chi-square on sparse categories), 297 unscored.
- Tables with a false claim, unchecked only 2, checked only 0; one-sided McNemar p 0.25.
