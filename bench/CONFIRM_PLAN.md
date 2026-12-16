# Confirmatory study, plan to be frozen at tag `confirm-v1`

Frozen 2026-12-12, before any confirmatory run (budget about $20, stop at $30).
Changes after the freeze are listed at the bottom.

## Data (`bench/confirm_data.py`)

Twenty-two public tables not used in development, 71 known relationships, each with its
source and location stored next to it. Raw files in `bench/realdata/raw/confirm`, SHA-256
checked at load.

Selection rule, written before any run:
- tabular, at most 35 columns after dropping row labels;
- at least 100 rows (the 30% held-out part must hold the 20 complete rows a test needs);
- at least 2 relationships stated in the dataset's documentation, the paper that
  introduced it, or a textbook that analyses it;
- not used in development (penguins, mpg, geyser, diamonds, wine and adult are excluded).

Candidates checked and dropped: energy efficiency, UCI air quality, heart disease, insurance,
wholesale, automobile, obesity, forest fires, Parkinsons, seeds, glass, Smarket (no usable
source or fewer than 2 relationships); concrete, tips, yacht (only 1 sourced relationship);
Ames (82 columns); LifeCycleSavings (50 rows).

| Table | Rows / columns | Known relationships |
|---|---|---|
| abalone | 2000 / 9 | rings with shell_weight, diameter, height, length, whole_weight |
| student (maths) | 395 / 33 | G3 with G2, G1, failures, absences, goout |
| mushroom | 2000 / 22 | class with odor, spore_print_color, stalk_surface_below_ring, habitat, cap_color |
| german credit | 1000 / 21 | credit_risk with status, credit_history, savings |
| bike (daily) | 731 / 12 | cnt with season, weathersit, weekday |
| iris | 150 / 5 | species with petal_length, petal_width, sepal_length |
| titanic | 891 / 9 | survived with sex, pclass, age |
| airquality | 153 / 6 | Ozone with Wind, Solar_R |
| wdbc | 569 / 31 | diagnosis with area_worst, smoothness_worst, texture_mean |
| bank | 2000 / 17 | y with duration, month |
| seoul bike | 2000 / 13 | Rented_Bike_Count with Temperature_C, Hour |
| california | 2000 / 10 | median_house_value with median_income, housing_median_age |
| advertising | 200 / 4 | sales with TV, radio, newspaper; radio with newspaper |
| credit | 400 / 11 | Balance with Income, Limit, Rating, Student |
| wage | 2000 / 9 | wage with age, year, education |
| hitters | 322 / 20 | Salary with Years, Hits, CRBI |
| carseats | 400 / 11 | Sales with ShelveLoc, Price, CompPrice, Age |
| default | 2000 / 4 | default with balance, student; student with balance |
| county | 2000 / 14 | homeownership with multi_unit; pop_change with median_hh_income; poverty with unemployment_rate |
| mariokart | 141 / 10 | cond with total_pr, wheels; total_pr with wheels |
| kidiq | 434 / 5 | kid_score with mom_hs, mom_iq, mom_work |
| earnings | 1816 / 14 | earn with height, male; height with weight |

Definitional pairs (secondary only) and pairs documented as unrelated (descriptive only) are
listed in the module. Null control per table: every column permuted independently.

## Arms (`bench/run_confirm.py`)

- **agent**: the wide-v1 agent, unchanged (claude-sonnet-5-5, effort medium, held-out
  check), 3 runs per table and per null control.
- **agent_hidden**: the same agent on the table with column names replaced by c01, c02, ...
  in a seeded random order and text labels replaced by L1, L2, ...; 3 runs per table and
  control. Answers "the model recalls famous datasets".
- **standard_bonf**: the comparator, chosen on the six pilot tables by the rule in
  `bench/pick_comparator.py`. Every pair once on the full table (Spearman, Kruskal-Wallis or
  chi-square by type), Bonferroni over all pairs. Pilot: 26 of 26 known findings, 0 claims on
  nulls. **standard_top10** is the same script cut to its 10 smallest p-values per table,
  the agent's claim budget (pilot 19 of 26).
- **agent_unchecked**: no held-out check, 1 run per null control.

Cost: 13 agent runs per table, 286 runs, about $19 at the pilot rate; the runner stops at
$30. Two workers.

## Pilot facts that shape the outcomes

On the six pilot tables, the agent (majority of 3 runs) found 18 of 26 known findings,
standard_top10 19, standard_bonf 26. Paired against standard_top10: agent only 5, script only
6. A test of "the agent finds more than standard statistics" would very likely fail.

## Outcomes (preregistered)

Primary outcomes, Holm over the two at one-sided 5%:
1. **Safety.** Runs with any false claim on null controls, agent (66 runs) against
   agent_unchecked (22 runs), Fisher exact test. Expected about 0 against most.
2. **Not worse than standard statistics.** Agent against standard_top10 over the 71 known
   relationships, paired non-inferiority with a margin of 15 percentage points (Tango score
   test). Power about 80% if the true difference is 0 and 42% of relationships are found by
   only one of the two, as in the pilot (simulated, 20,000 draws); 52% with a 10-point margin.

Secondary: agent_hidden against agent (names hidden), agent against standard_bonf
(descriptive), false claims of every arm on nulls, definitional pairs, documented nulls, and
the free replay of "correct for every test looked at" on the agent ledgers.

Also reported as secondary, as planned in the draft: the one-sided sign test of the agent
against standard_top10 and against standard_bonf in the direction "agent finds more". The
pilot predicts it fails; it is reported whatever the result.

The primaries were changed from the draft's superiority test after the pilot comparison above
and before any confirmatory data were collected; the paper says so.

A known relationship counts as found by an agent arm when at least 2 of its 3 runs
rediscover it (`bench/analyze_confirm.py`). Paired tests use only tables where every arm
finished. Errors are rerun once; runs lost to the cost stop are reported as missing.

## Changes after the freeze

1. (2026-12-12, after the run, found when the result was read.) The Tango statistic in
   `bench/analyze_confirm.py` used a wrong variance and gave z = 11.18 for 9 against 8
   discordant pairs. It now takes the variance at the restricted maximum-likelihood cell
   probabilities, checked against a direct numerical maximisation (z = 2.62, p = 0.0044).
   The P2 decision is unchanged (rejected either way). The power figure above came from the
   faulty function: correctly computed, power with a 15-point margin was about 63% at the
   pilot's 42% discordance and about 81% at the 24% observed here.
