# Testing and Results

## Test levels

| Command | Scope |
|---|---|
| `python reefactor.py test` | Complete test suite |
| `python -m pytest tests/test_core.py -q` | Legacy core contracts |
| `python -m pytest tests/test_gbr_study.py -q` | Geography and observation contracts |
| `python -m pytest tests/test_research.py -q` | Research pipeline and failure injection |
| `python reefactor.py collect` | Safe local checks with a result JSON |

## Safe collection command

`collect` runs only offline catalog/planning checks and tests. It does not
download environmental data or biological labels.

Output is written to:

- `results/latest.json`
- `results/run-<UTC-time>.json`

The record contains command exit codes plus captured output. A missing
dependency or failed test is marked as a real failure, not hidden.

## Real data

Real downloads are separate commands:

```powershell
python run_research.py ingest --profile gbr_wave_public
python run_research.py coralwatch --expected-sha256 <known-digest>
python run_research.py colonies
python run_research.py survey-design
```

Only a completed run with status `READY` is model-ready. `report` or `cohort`
commands should receive that run's directory.

## Scientific claim rule

A test result, plan or low SST error is not enough evidence for a bleaching
prediction claim. Report biological targets, prevalence, blocked folds, support
counts and held-out outcomes separately.
