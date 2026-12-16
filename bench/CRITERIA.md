# Sequence benchmark: criteria (frozen before the first run)

Written 2026-12-10, before any benchmark result was seen. Changes after the first run must be
listed at the bottom with the reason, and results from before the change reported as such.

## Detector under test (step 3)

`patternagent.survey.run_survey` with defaults: held-out fraction 0.3 (contiguous tail),
alpha 0.01, Bonferroni over the battery on exploration and over the candidates on held-out,
64 shuffles per test, scorer `best` (order-1 KT Markov and adaptive local code, Bonferroni
factor 2), 16 equal-frequency bins.

## Data

n = 4000 per dataset. Plants and strengths are in `plants.py`:

| plant | strength | target claim | allowed claims |
|---|---|---|---|
| noise_gauss, noise_t3, noise_ints | none | none | none |
| periodic (sine, period 5–60, random phase) | amplitude / noise sd: 0.1 0.2 0.3 0.5 0.8 | period (multiple of the planted one) | order, coarse |
| ar1 | rho: 0.05 0.1 0.15 0.2 0.3 | order | coarse |
| arch1 | alpha: 0.1 0.2 0.3 0.5 0.7 | nonlinear | order, coarse |
| levels (piecewise-constant mean) | level sd: 0.1 0.2 0.3 0.5 0.8 | coarse | order, nonlinear |

ar1 doubles as the tempting fake for periodicity and nonlinearity (red noise looks periodic
and is linear). The claim mapping is in `criteria.py`.

## Outcomes

1. Detection rate per plant and strength (target confirmed; period must be a multiple).
2. False-alarm rate on noise: fraction of noise datasets with any confirmed claim. Expected
   at most about alpha = 0.01 per stage if the p-values are calibrated.
3. False-claim rate per plant: fraction of datasets with any confirmed false claim.

Replicates: 10 per (plant, strength), 40 per noise plant. Dataset seeds are derived from
(plant, strength, replicate), so runs are reproducible.

## Changes after the first run

(none yet)
