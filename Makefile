.PHONY: help doctor setup test collect plan catalog survey ingest derive_mmm train eval baseline ablation noaa_baseline early_warning plot smoke all clean research-plan

# Use the active environment. Override with make PYTHON=/path/to/python.
PYTHON ?= python
PIP = $(PYTHON) -m pip

help:
	@echo.
	@echo  Reefactor — beginner command center
	@echo  ==================================
	@echo  make setup          Install the pinned Python 3.11 research environment
	@echo  make doctor         Check local files and Python setup
	@echo  make test           Run every test
	@echo  make collect        Run safe checks and save results/latest.json
	@echo  make catalog        List all data-source and label definitions
	@echo  make plan           Review an offline full-GBR resource plan
	@echo  make survey         Audit the real-observation study design
	@echo  make all            Run the FULL pipeline: ingest+train+baseline+eval+plot
	@echo  make smoke          Run end-to-end smoke test (no real data needed, ~30s)
	@echo  make ingest         Stream satellite data and build the Zarr data store
	@echo  make derive_mmm     Recover the true NOAA CRW MMM climatology sidecar
	@echo  make train          Train the Physics-Informed ConvLSTM (PhyConvLSTM)
	@echo  make eval           Evaluate the best trained PINN and print metrics
	@echo  make baseline       Train the Vanilla ConvLSTM baseline (no physics loss)
	@echo  make ablation       Train the ablation: PINN with K=0 (advection only)
	@echo  make noaa_baseline  Run the NOAA CRW operational DHW algorithm baseline
	@echo  make early_warning  Physics-residual early-warning precursor analysis
	@echo  make plot           Generate all paper figures from saved checkpoints
	@echo  make clean          Remove Python cache files
	@echo.

install:
	$(PIP) install -r requirements.txt

setup:
	$(PYTHON) -m pip install -r requirements-research.lock

doctor:
	$(PYTHON) reefactor.py doctor

collect:
	$(PYTHON) reefactor.py collect

catalog:
	$(PYTHON) reefactor.py catalog

plan:
	$(PYTHON) reefactor.py plan

survey:
	$(PYTHON) reefactor.py survey

test:
	$(PYTHON) -m pytest tests -q

research-plan:
	$(PYTHON) run_research.py plan --config configs/gbr_study.yaml --common-window

all:
	$(PYTHON) run_all.py

ingest:
	$(PYTHON) run_ingestion.py

derive_mmm:
	$(PYTHON) run_derive_mmm.py

train:
	$(PYTHON) run_pinns.py

eval:
	$(PYTHON) run_eval.py

baseline:
	$(PYTHON) run_baseline.py

ablation:
	$(PYTHON) run_ablation.py

noaa_baseline:
	$(PYTHON) run_noaa_dhw_baseline.py

early_warning:
	$(PYTHON) run_early_warning.py

plot:
	$(PYTHON) run_plot_figures.py

smoke:
	$(PYTHON) run_smoke_test.py

clean:
	@echo Cleaning up Python cache files...
	powershell -Command "Get-ChildItem -Path . -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue"
	powershell -Command "Get-ChildItem -Path . -Recurse -File -Filter *.pyc | Remove-Item -Force -ErrorAction SilentlyContinue"
