# Reefactor Quick Start

## Read this first

Reefactor has two separate areas:

1. `src/reef/` is the current GBR research pipeline.
2. `src/` files outside `src/reef/` support the earlier SST/DHW experiment.

Do not mix files, stores or checkpoints between a current research run and an
earlier experiment. The current pipeline is the starting point for new work.

## Safe commands

Run these commands from the repository root:

```powershell
python reefactor.py doctor
python reefactor.py setup
python reefactor.py test
python reefactor.py collect
python reefactor.py plan
python reefactor.py survey
python reefactor.py catalog
```

These commands use real dependencies and real configuration. Planning and
catalog inspection do not download data. Testing uses local fixtures, never
real production stores.

## Where to look

| Folder or file | What it contains |
|---|---|
| `reefactor.py` | Beginner-friendly command center |
| `run_research.py` | Direct research CLI |
| `train_research.py` | Train a completed research cube |
| `configs/research.yaml` | Small default and source profiles |
| `configs/gbr_study.yaml` | Full-GBR study settings |
| `src/reef/catalog.py` | Registered data fields and sources |
| `src/reef/planning.py` | Offline request and memory planning |
| `src/reef/pipeline.py` | Data-run state machine and publication |
| `src/reef/study.py` | Real-observation experiment and block design |
| `tests/` | Unit, integration and failure-injection tests |
| `docs/` | Scientific protocols and architecture |
| `results/` | Dated and latest safe command results |

## Real-data rule

Reefactor refuses synthetic environmental values, invented bleaching targets,
silent missing-field substitution and partial model-ready stores.

A network command can fail. That is intentional: a failed real-data fetch must
remain visible instead of being replaced with a convenient fake result.

## Next phase

The next scientific stage is not “more features.” It is:

1. Build a real, completed environmental run.
2. Freeze a real-observation cohort before model fitting.
3. Preserve temporal and 50 km spatial separation.
4. Compare a thermal baseline against ocean/wave/meteorology ablations.
5. Report failures, support gaps and no-result findings honestly.

For a short written checklist, run:

```powershell
python reefactor.py next
```
