# patternagent

A data-analysis agent whose findings count only after a held-out check. A language model
explores part of a dataset with a fixed set of statistical tests and nominates at most ten of
them. Code then repeats each nominated test, unchanged, on rows the model never saw and
computes a permutation p-value that is valid whatever the search did. Only tests that pass
this check are reported.

This repository holds the agent, the check, the benchmarks, the preregistered study plans and
the scripts behind every number in the accompanying paper.

## Install

Python 3.12 or later.

    python -m venv .venv
    .venv/bin/pip install -e ".[agent,dev]"     # Windows: .venv\Scripts\pip
    .venv/bin/pytest -q

The tests make no model calls. Runs that call a model read the Anthropic key from
`PATTERNAGENT_ANTHROPIC_API_KEY` or `ANTHROPIC_API_KEY`; the second-model runs read
`OPENROUTER_API_KEY`.

## Layout

    src/patternagent/core      tests, shuffles, the held-out split and check, the test ledger
    src/patternagent/adapters  tables and sequences
    src/patternagent/agent     the agent loop (loop.py, wide.py), model clients, views
    bench/                     benchmarks, study runners, analyses, plans and results
    bench/realdata/raw         public tables used by the studies
    scripts/                   run scripts and figure code
    tests/                     unit tests

## Studies

Each study has a plan written and frozen before any model was called. Changes after a freeze
are dated at the end of each plan. `bench/RESULTS.md` records every run and its outcome.

| Study | Plan | Runner | Analysis |
|---|---|---|---|
| Synthetic evaluation | `bench/EVAL_PLAN.md` | `scripts/run_eval.sh` | `bench/analyze_eval.py` |
| Comparison with fixed scripts | `bench/COMPARE_PLAN.md` | `scripts/run_compare.sh` | `bench/analyze_compare.py` |
| Adversarial search | `bench/WP3_PLAN.md` | `scripts/run_wp3.sh` | `bench/wp3_adversary.py`, `bench/wp3_addendum.py` |
| Wide synthetic tables | `bench/WIDE_PLAN.md` | `scripts/run_wide.sh` | `bench/analyze_wide.py` |
| Agent without the check | `bench/UNCHECKED_PLAN.md` | `bench/run_wide.py` | `bench/analyze_wide.py` |
| Real tables | `bench/REAL_PLAN.md` | `scripts/run_real.sh` | `bench/run_real.py` |
| Confirmatory study | `bench/CONFIRM_PLAN.md` | `bench/run_confirm.py` | `bench/analyze_confirm.py` |
| Second model | `bench/CONFIRM_M2_PLAN.md` | `bench/run_confirm_m2.py` | `bench/analyze_confirm_m2.py` |
| Necessity pilots | `bench/NECESSITY_PLAN.md` | `bench/run_necessity_pilot*.py` | built into the runners |

Git tags named in the plans (for example `eval-v1`, `confirm-v1`) refer to the development
history in which each plan was frozen. Raw result files (agent transcripts, test ledgers,
per-run results) are deposited separately at
https://doi.org/10.5281/zenodo.25351984 (repository github.com/lyuhongju1/patternagent-results);
copy its `results/` folder to `bench/results/` to rerun the analyses.

## Data

The confirmatory tables are in `bench/realdata/raw/confirm`; `bench/confirm_data.py` gives
each source and its documented relationships. The 12 wider tables of the third necessity
pilot are too large to include. `bench/wide_data.py` states the selection rule, gives the
OpenML ids and checks each downloaded file against its SHA-256 hash.

## Figures

    python scripts/make_figures.py

reads the result files and writes the figures to `figures/`.

## License

MIT. See `LICENSE`.
