# EU ETS Electricity Ablation And NHITS Plan Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish tonight's scoped work: electricity feature ablation, VAR/Granger evidence for lagged carbon-electricity interaction, and at least one NHITS run using selected electricity features.

**Architecture:** Keep the carbon pipeline separate from the original PJM hourly pipeline. Treat electricity variables as forecast-safe historical exogenous variables only, selected from train data and injected into NHITS through the existing `--power-selection-json` path.

**Tech Stack:** Python, pandas, numpy, optional statsmodels, existing `src/pjm_forecast/eu_ets_secondary_nhits.py`, local `.venv`/PowerShell execution with logs.

---

## Scope Decision

Tonight is realistic for items 1, 2, and 3 if we keep them bounded:

- Item 0: Complete first. Repair or bootstrap the local Python environment; tonight uses local `.venv`, not AutoDL.
- Item 1: Complete. Generate selected electricity feature sets and run lightweight ablation.
- Item 2: Complete. Produce VAR/Granger-style statistical evidence on lagged predictive interaction.
- Item 3: Complete if the repaired local environment has `torch`/`neuralforecast`; otherwise complete Items 1 and 2, record the dependency blocker, and stop before NHITS training.

Do not implement Item 4 tonight. Multi-task NHITS should be a separate plan because it changes target structure, data tensors, loss weighting, model output contract, and evaluation.

---

## File Map

- Modify: `scripts/experiments/train_eu_ets_secondary_nhits.py`
  - Already supports `--power-selection-json`; use it for NHITS electricity feature injection.
- Modify or create: `.tmp/select_power_features.py`
  - Generate train-only selected electricity feature JSONs for top-15, top-30, and compact core variants.
- Modify or create: `.tmp/check_power_feature_validity.py`
  - Lightweight Ridge/Spearman ablation diagnostic.
- Create: `.tmp/run_power_granger.py`
  - VAR/Granger diagnostic using differenced or return-transformed carbon/electricity series.
- Create: `artifacts_experiments/eu_ets_power_feature_ablation/`
  - Store feature selection outputs and lightweight ablation reports.
- Create: `artifacts_experiments/eu_ets_power_granger/`
  - Store Granger/VAR summary CSV/JSON.
- Create: `artifacts_experiments/eu_ets_secondary_nhits_power_selected*/`
  - Store NHITS predictions, metrics, configs, and snapshots.
- Create if useful: `.tmp/run_local_power_nhits_ablation.ps1`
  - Local PowerShell runner that writes logs and keeps all artifacts under `artifacts_experiments/`.

---

### Task 0: Local Environment Bootstrap

**Files:**
- Use: `.venv\Scripts\python.exe`
- Use: `pyproject.toml`

- [ ] **Step 1: Confirm project Python**

Run:

```powershell
.venv\Scripts\python.exe --version
```

Expected:

```text
Python 3.12.x
```

Do not use bare `python` tonight because the Windows default interpreter can be Python 3.14, while this project requires `>=3.10,<3.13`.

- [ ] **Step 2: Repair pip if missing**

Run:

```powershell
.venv\Scripts\python.exe -m pip --version
```

If this prints `No module named pip`, run:

```powershell
.venv\Scripts\python.exe -m ensurepip --upgrade
.venv\Scripts\python.exe -m pip install --upgrade pip
```

Expected:

```text
pip ... from ...\.venv\...
```

- [ ] **Step 3: Install local ML dependencies**

Run:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,ml]"
```

Expected:

```text
Successfully installed ...
```

- [ ] **Step 4: Verify neural dependencies**

Run:

```powershell
@'
import importlib.util
for name in ["torch", "neuralforecast"]:
    print(name, "OK" if importlib.util.find_spec(name) else "MISSING")
'@ | .venv\Scripts\python.exe -
```

Expected:

```text
torch OK
neuralforecast OK
```

If either package is still missing after installation, do not start NHITS. Finish Task 1 and Task 2, then record the dependency failure in the run notes.

---

### Task 1: Electricity Feature Selection And Lightweight Ablation

**Files:**
- Use: `.tmp/select_power_features.py`
- Use: `.tmp/check_power_feature_validity.py`
- Input: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv`
- Output: `data/processed/eu_ets/power_feature_selection_train_only_top15.json`
- Output: `data/processed/eu_ets/power_feature_selection_train_only_top30.json`
- Output: `artifacts_experiments/eu_ets_power_feature_ablation/feature_ablation_summary.txt`

- [ ] **Step 1: Generate top-15 selected feature JSON**

Run:

```powershell
.venv\Scripts\python.exe .tmp\select_power_features.py `
  --top-k 15 `
  --redundancy-threshold 0.95 `
  --min-abs-train-spearman 0.20 `
  --output data\processed\eu_ets\power_feature_selection_train_only_top15.json
```

Expected:

```text
selected_count=15
```

- [ ] **Step 2: Generate top-30 selected feature JSON**

Run:

```powershell
.venv\Scripts\python.exe .tmp\select_power_features.py `
  --top-k 30 `
  --redundancy-threshold 0.97 `
  --min-abs-train-spearman 0.15 `
  --output data\processed\eu_ets\power_feature_selection_train_only_top30.json
```

Expected:

```text
selected_count=30
```

- [ ] **Step 3: Run lightweight validity report**

Run:

```powershell
.venv\Scripts\python.exe .tmp\check_power_feature_validity.py --top-k 30
```

Expected:

```text
same_day_power_columns_are_not_used=True
Ridge group ablation
Spearman stability
Standardized Ridge coefficient ranking
```

- [ ] **Step 4: Save ablation summary**

Create `artifacts_experiments/eu_ets_power_feature_ablation/feature_ablation_summary.txt` with:

```text
Input: data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv
Selection: train-only Spearman + redundancy pruning
Leakage policy: same-day power columns excluded
Candidate sets: top15, top30, all_power_stress
Decision: NHITS should compare auction-only vs selected electricity features, not all 100 power features by default.
```

- [ ] **Step 5: Commit only tracked code if desired**

Do not add raw API data. Do not add `.tmp` scripts unless the user explicitly wants them tracked.

---

### Task 2: VAR / Granger Lagged Interaction Evidence

**Files:**
- Create: `.tmp/run_power_granger.py`
- Input: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv`
- Output: `artifacts_experiments/eu_ets_power_granger/granger_summary.csv`
- Output: `artifacts_experiments/eu_ets_power_granger/granger_summary.json`

- [ ] **Step 1: Implement Granger script**

Create `.tmp/run_power_granger.py` with these behaviors:

```python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv")
DEFAULT_OUTPUT_DIR = Path("artifacts_experiments/eu_ets_power_granger")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-lag", type=int, default=10)
    return parser.parse_args()
```

The script must:

- load `ds`, `y`, selected electricity features;
- transform `y` and electricity levels to first differences or returns;
- test `electricity_lags -> carbon` and `carbon_lags -> electricity`;
- report lag, F-statistic, p-value, direction, feature name;
- use `statsmodels` if available, otherwise use a numpy OLS restricted/unrestricted F-test fallback.

- [ ] **Step 2: Use a compact electricity variable set**

Use these variables first:

```python
POWER_GRANGER_COLUMNS = [
    "power_da_eu_mean_lag1",
    "power_da_eu_peak_mean_lag1",
    "power_da_de_lu_mean_lag1",
    "power_da_fr_mean_lag1",
    "power_da_nl_mean_lag1",
    "power_da_it_north_mean_lag1",
    "power_da_nl_peak_mean_roll20_std_lag1",
    "power_da_de_lu_peak_mean_roll20_std_lag1",
]
```

- [ ] **Step 3: Run Granger diagnostics**

Run:

```powershell
.venv\Scripts\python.exe .tmp\run_power_granger.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv `
  --output-dir artifacts_experiments\eu_ets_power_granger `
  --max-lag 10
```

Expected:

```text
written artifacts_experiments/eu_ets_power_granger/granger_summary.csv
written artifacts_experiments/eu_ets_power_granger/granger_summary.json
```

- [ ] **Step 4: Interpret cautiously**

Use wording:

```text
The tests provide evidence of lagged predictive interaction / Granger causality, not structural causality.
```

Do not write:

```text
Electricity causes carbon prices.
```

---

### Task 3: NHITS Electricity Feature Ablation

**Files:**
- Use: `scripts/experiments/train_eu_ets_secondary_nhits.py`
- Use: `src/pjm_forecast/eu_ets_secondary_nhits.py`
- Input baseline: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_exog_model_ready_2019_2026.csv`
- Input power: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv`
- Selection: `data/processed/eu_ets/power_feature_selection_train_only_top15.json`
- Selection: `data/processed/eu_ets/power_feature_selection_train_only_top30.json`

- [ ] **Step 1: Check local neural training environment**

Run:

```powershell
@'
import importlib.util
for name in ["torch", "neuralforecast"]:
    print(name, "OK" if importlib.util.find_spec(name) else "MISSING")
'@ | .venv\Scripts\python.exe -
```

Expected:

```text
torch OK
neuralforecast OK
```

If either package is missing, do not start NHITS tonight until the local environment is installed. Continue with Task 1 and Task 2 only.

- [ ] **Step 2: Smoke run selected-power NHITS locally**

Run with minimal steps:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top15.json `
  --output-dir artifacts_experiments\eu_ets_secondary_nhits_power_top15_smoke `
  --split validation `
  --max-steps 1 `
  --max-origins 2
```

Expected:

```text
predictions: ...
metrics: ...
snapshot: ...
```

- [ ] **Step 3: Run validation ablation candidates locally**

Run auction-only validation:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_exog_model_ready_2019_2026.csv `
  --output-dir artifacts_experiments\eu_ets_secondary_nhits_auction_only_validation `
  --split validation `
  --max-steps 600
```

Run top-15 validation:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top15.json `
  --output-dir artifacts_experiments\eu_ets_secondary_nhits_power_top15_validation `
  --split validation `
  --max-steps 600
```

Run top-30 validation:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top30.json `
  --output-dir artifacts_experiments\eu_ets_secondary_nhits_power_top30_validation `
  --split validation `
  --max-steps 600
```

- [ ] **Step 4: Choose one candidate for test**

Selection rule:

```text
Choose the selected-power candidate only if validation MAE or RMSE improves over auction-only without worsening horizon-level metrics broadly.
If top15 and top30 disagree, prefer top15 unless top30 has a clear validation gain.
```

- [ ] **Step 5: Run test for chosen candidate locally**

Example top-15 test command:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top15.json `
  --output-dir artifacts_experiments\eu_ets_secondary_nhits_power_top15_test `
  --split test `
  --max-steps 600
```

- [ ] **Step 6: Preserve artifacts**

Check every output directory contains:

```text
predictions_*.csv
metrics_*.csv
run_config.json
snapshots/
```

---

### Task 4: Local Execution Guardrails

**Files:**
- Create if useful: `.tmp/run_local_power_nhits_ablation.ps1`

- [ ] **Step 1: Use a local log directory**

Run:

```powershell
New-Item -ItemType Directory -Force artifacts_experiments\local_logs | Out-Null
```

- [ ] **Step 2: Run long jobs with transcript logs**

Example:

```powershell
Start-Transcript -Path artifacts_experiments\local_logs\nhits_power_top15_validation.log
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_exog_model_ready_2019_2026.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top15.json `
  --output-dir artifacts_experiments\eu_ets_secondary_nhits_power_top15_validation `
  --split validation `
  --max-steps 600
Stop-Transcript
```

- [ ] **Step 3: Keep the machine local-only tonight**

Do not run `scp`, `rsync`, or SSH upload commands tonight. Do not touch the AutoDL instance.

---

## Tonight Success Criteria

- [ ] `power_feature_selection_train_only_top15.json` and `power_feature_selection_train_only_top30.json` exist.
- [ ] Lightweight ablation summary exists.
- [ ] Granger summary CSV/JSON exists.
- [ ] Local neural environment check passes, or training is explicitly deferred because `torch`/`neuralforecast` is missing.
- [ ] At least one selected-power NHITS smoke run succeeds if local neural dependencies are available.
- [ ] At least auction-only and one selected-power validation run finish locally if local neural dependencies are available.
- [ ] If runtime allows, selected candidate test run finishes.
- [ ] All metrics and configs are preserved under `artifacts_experiments/`.

## Risk Controls

- Do not use same-day power columns as NHITS future exogenous inputs.
- Do not claim structural causality from Granger tests.
- Do not compare selected-power test metrics unless selection was based only on train/validation.
- Do not run all 100 power features as the primary candidate; keep it stress-only.
- Do not upload to AutoDL tonight.
- Do not leave orphan local Python training processes; check Task Manager or `Get-Process python` after interruption.
