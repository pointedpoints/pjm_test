# EU ETS Tonight NHITS And XGBoost Full Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run one controlled overnight EU ETS carbon-price experiment batch with XGBoost feature ablation, NHITS feature ablation, and a small NHITS window-length sanity check.

**Architecture:** Keep the carbon-price pipeline separate from the PJM hourly pipeline. Use the already prepared `trimmed_nonan` ENTSO-E fundamentals dataset for all selected-power NHITS runs, and use train-only selection JSON files to inject historical exogenous variables through the existing `--power-selection-json` path. XGBoost is used as a cheap nonlinear feature screener before spending time on NHITS.

**Tech Stack:** Python 3.12 repo `.venv`, pandas, XGBoost, NeuralForecast/Torch NHITS wrapper, existing `.tmp` experiment scripts, PowerShell logs, artifacts under `artifacts_experiments/`.

---

## Decision For Tonight

Do not run a full NHITS grid over `input_size` immediately.

Run order:

1. XGBoost feature ablation first.
2. NHITS feature ablation with `input_size=35`.
3. NHITS `input_size=70` only for the best one or two validation candidates.
4. `input_size=120` only if `70` clearly improves over `35`; otherwise skip tonight.
5. Multi-seed NHITS only after feature set and window are chosen.

This isolates the largest new question first: whether official ENTSO-E electricity fundamentals add useful signal beyond the old electricity-price features.

---

## File Map

- Use: `.venv\Scripts\python.exe`
  - Repo-local Python interpreter.
- Use: `data/processed/eu_ets/eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv`
  - Supervised h=5 frame for tree baselines.
- Use: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv`
  - Main NHITS input for tonight; starts `2019-02-04`, has no missing cells in lagged/rolling `power_*` features.
- Use: `data/processed/eu_ets/power_feature_selection_train_only_top30.json`
  - Old price-feature top30 selection.
- Use: `data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_top30.json`
  - Combined top30 selection from price and fundamentals.
- Use: `data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_fundamental_top30.json`
  - Fundamental-only top30 selection.
- Use: `data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json`
  - Balanced set: 15 price features plus 30 fundamental features.
- Use: `.tmp/run_tree_power_baselines.py`
  - Existing XGBoost/LightGBM rolling h=5 script. Tonight use `--models xgboost`.
- Use: `scripts/experiments/train_eu_ets_secondary_nhits.py`
  - Existing NHITS training entrypoint.
- Create: `artifacts_experiments/tonight_2026_06_24/`
  - Parent folder for logs, XGBoost runs, NHITS runs, and run notes.

---

## Task 1: Preflight Checks

**Files:**
- Read: `.venv\Scripts\python.exe`
- Read: key input CSV/JSON files listed above.
- Create: `artifacts_experiments/tonight_2026_06_24/preflight_summary.txt`

- [ ] **Step 1: Confirm the worktree**

Run:

```powershell
git status --short --branch
```

Expected:

```text
## codex/eu-ets-carbon-spike
```

Do not run tonight in `D:\pjm_remaster`; use `D:\pjm_remaster_eu_ets_clean`.

- [ ] **Step 2: Confirm Python dependencies**

Run:

```powershell
@'
import importlib.util
for name in ["pandas", "numpy", "xgboost", "torch", "neuralforecast"]:
    print(name, "OK" if importlib.util.find_spec(name) else "MISSING")
'@ | .venv\Scripts\python.exe -
```

Expected:

```text
pandas OK
numpy OK
xgboost OK
torch OK
neuralforecast OK
```

If `torch` or `neuralforecast` is missing, run only XGBoost tonight and stop before NHITS.

- [ ] **Step 3: Confirm data files**

Run:

```powershell
@'
from pathlib import Path
paths = [
    "data/processed/eu_ets/eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv",
    "data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv",
    "data/processed/eu_ets/power_feature_selection_train_only_top30.json",
    "data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_top30.json",
    "data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_fundamental_top30.json",
    "data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json",
]
for path in paths:
    p = Path(path)
    print(path, "OK", p.stat().st_size if p.exists() else "MISSING")
'@ | .venv\Scripts\python.exe -
```

Expected: every line contains `OK`.

- [ ] **Step 4: Create tonight artifact root**

Run:

```powershell
New-Item -ItemType Directory -Force artifacts_experiments\tonight_2026_06_24\logs | Out-Null
```

Expected: command exits with code `0`.

---

## Task 2: XGBoost Feature Ablation

**Files:**
- Use: `.tmp/run_tree_power_baselines.py`
- Use input: `data/processed/eu_ets/eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv`
- Use input: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv`
- Write: `artifacts_experiments/tonight_2026_06_24/xgboost_*`

Run only XGBoost in this stage. Do not include TFT. Do not tune hyperparameters tonight.

- [ ] **Step 1: Run auction baseline**

Run:

```powershell
.venv\Scripts\python.exe .tmp\run_tree_power_baselines.py `
  --supervised-input data\processed\eu_ets\eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv `
  --power-input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\xgboost_auction `
  --models xgboost `
  --feature-sets auction `
  --splits validation test `
  --seeds 7
```

Expected:

```text
run split=validation seed=7 model=xgboost feature_set=auction
run split=test seed=7 model=xgboost feature_set=auction
```

- [ ] **Step 2: Run old price top30**

Run:

```powershell
.venv\Scripts\python.exe .tmp\run_tree_power_baselines.py `
  --supervised-input data\processed\eu_ets\eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv `
  --power-input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\xgboost_price_top30 `
  --models xgboost `
  --feature-sets power_top30 `
  --splits validation test `
  --seeds 7
```

Expected: output directory contains `overall_metrics.csv` and prediction CSV files.

- [ ] **Step 3: Run combined top30**

Run:

```powershell
.venv\Scripts\python.exe .tmp\run_tree_power_baselines.py `
  --supervised-input data\processed\eu_ets\eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv `
  --power-input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\xgboost_combined_top30 `
  --models xgboost `
  --feature-sets power_top30 `
  --splits validation test `
  --seeds 7
```

Expected: output directory contains `overall_metrics.csv` and prediction CSV files.

- [ ] **Step 4: Run fundamental-only top30**

Run:

```powershell
.venv\Scripts\python.exe .tmp\run_tree_power_baselines.py `
  --supervised-input data\processed\eu_ets\eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv `
  --power-input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_fundamental_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\xgboost_fundamental_top30 `
  --models xgboost `
  --feature-sets power_top30 `
  --splits validation test `
  --seeds 7
```

Expected: output directory contains `overall_metrics.csv` and prediction CSV files.

- [ ] **Step 5: Run balanced price15 + fund30**

Run:

```powershell
.venv\Scripts\python.exe .tmp\run_tree_power_baselines.py `
  --supervised-input data\processed\eu_ets\eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv `
  --power-input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\xgboost_balanced_price15_fund30 `
  --models xgboost `
  --feature-sets power_top30 `
  --splits validation test `
  --seeds 7
```

Expected: output directory contains `overall_metrics.csv` and prediction CSV files.

- [ ] **Step 6: Aggregate XGBoost metrics**

Run:

```powershell
@'
from pathlib import Path
import pandas as pd
root = Path("artifacts_experiments/tonight_2026_06_24")
rows = []
for path in sorted(root.glob("xgboost_*/overall_metrics.csv")):
    frame = pd.read_csv(path)
    frame["run_name"] = path.parent.name
    rows.append(frame)
out = pd.concat(rows, ignore_index=True)
out.to_csv(root / "xgboost_feature_ablation_metrics.csv", index=False)
print(out[out["horizon"].eq("overall")].sort_values(["split", "mae"])[["split", "run_name", "mae", "rmse", "direction_accuracy"]].to_string(index=False))
'@ | .venv\Scripts\python.exe -
```

Expected: a sorted validation/test table prints, and `xgboost_feature_ablation_metrics.csv` is written.

---

## Task 3: NHITS Feature Ablation With Fixed Window

**Files:**
- Use: `scripts/experiments/train_eu_ets_secondary_nhits.py`
- Input: `data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv`
- Write: `artifacts_experiments/tonight_2026_06_24/nhits_*`

Use `input_size=35` for the first NHITS pass. This keeps the comparison focused on feature sets.

- [ ] **Step 1: NHITS smoke test**

Run:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_fundamental_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_smoke `
  --split validation `
  --horizon 5 `
  --input-size 35 `
  --max-steps 1 `
  --max-origins 2 `
  --seed 7
```

Expected: metrics and predictions are written under `nhits_smoke`.

- [ ] **Step 2: Run auction-only validation**

Run:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_auction_input35_validation_seed7 `
  --split validation `
  --horizon 5 `
  --input-size 35 `
  --max-steps 600 `
  --seed 7
```

Expected: validation predictions and metrics are written.

- [ ] **Step 3: Run price top30 validation**

Run:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_feature_selection_train_only_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_price_top30_input35_validation_seed7 `
  --split validation `
  --horizon 5 `
  --input-size 35 `
  --max-steps 600 `
  --seed 7
```

Expected: validation predictions and metrics are written.

- [ ] **Step 4: Run combined top30 validation**

Run:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_combined_top30_input35_validation_seed7 `
  --split validation `
  --horizon 5 `
  --input-size 35 `
  --max-steps 600 `
  --seed 7
```

Expected: validation predictions and metrics are written.

- [ ] **Step 5: Run fundamental-only top30 validation**

Run:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_fundamental_top30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_fundamental_top30_input35_validation_seed7 `
  --split validation `
  --horizon 5 `
  --input-size 35 `
  --max-steps 600 `
  --seed 7
```

Expected: validation predictions and metrics are written.

- [ ] **Step 6: Run balanced price15 + fund30 validation**

Run:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_balanced_price15_fund30_input35_validation_seed7 `
  --split validation `
  --horizon 5 `
  --input-size 35 `
  --max-steps 600 `
  --seed 7
```

Expected: validation predictions and metrics are written.

---

## Task 4: NHITS Window Sanity Check

**Files:**
- Read: metrics from Task 3.
- Write: `artifacts_experiments/tonight_2026_06_24/nhits_*_input70_validation_seed7`

Only run this after Task 3 validation metrics exist.

- [ ] **Step 1: Rank NHITS validation runs**

Run:

```powershell
@'
from pathlib import Path
import pandas as pd
root = Path("artifacts_experiments/tonight_2026_06_24")
rows = []
for path in root.glob("nhits_*_input35_validation_seed7/nhits_secondary_validation_metrics.csv"):
    frame = pd.read_csv(path)
    frame["run_name"] = path.parent.name
    rows.append(frame)
out = pd.concat(rows, ignore_index=True)
overall = out[out["horizon"].eq("overall")].sort_values("mae")
overall.to_csv(root / "nhits_input35_validation_ranking.csv", index=False)
print(overall[["run_name", "mae", "rmse", "smape"]].to_string(index=False))
'@ | .venv\Scripts\python.exe -
```

Expected: `nhits_input35_validation_ranking.csv` is written.

- [ ] **Step 2: Select at most two candidates**

Selection rule:

```text
Run input_size=70 only for the two lowest validation MAE candidates.
If a candidate improves MAE but worsens every horizon after h1, prefer the next candidate.
```

- [ ] **Step 3: Run input_size=70 for selected candidates**

Example command for the balanced set:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_balanced_price15_fund30_input70_validation_seed7 `
  --split validation `
  --horizon 5 `
  --input-size 70 `
  --max-steps 600 `
  --seed 7
```

Expected: validation predictions and metrics are written.

- [ ] **Step 4: Decide whether to skip input_size=120**

Use this rule:

```text
Skip input_size=120 unless input_size=70 improves validation MAE by at least 2% over input_size=35 and does not worsen h1/h2.
```

If `input_size=120` is justified, run it for only the single best feature set.

---

## Task 5: Final Test Runs

**Files:**
- Read: validation rankings from Task 3 and Task 4.
- Write: `artifacts_experiments/tonight_2026_06_24/nhits_*_test_seed*`

Do not select models using test metrics.

- [ ] **Step 1: Choose final NHITS candidate from validation**

Write a one-paragraph note to:

```text
artifacts_experiments/tonight_2026_06_24/final_candidate_decision.txt
```

The note must include:

```text
Chosen feature set:
Chosen input_size:
Validation MAE:
Validation RMSE:
Reason:
```

- [ ] **Step 2: Run final NHITS test seed 7**

Use the chosen feature set and chosen `input_size`.

Example for balanced input70:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_balanced_price15_fund30_input70_test_seed7 `
  --split test `
  --horizon 5 `
  --input-size 70 `
  --max-steps 600 `
  --seed 7
```

Expected: test predictions and metrics are written.

- [ ] **Step 3: Run multi-seed only if runtime remains**

Run seeds `11` and `23` only for the final candidate.

Example seed 11:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_balanced_price15_fund30_input70_test_seed11 `
  --split test `
  --horizon 5 `
  --input-size 70 `
  --max-steps 600 `
  --seed 11
```

Example seed 23:

```powershell
.venv\Scripts\python.exe scripts\experiments\train_eu_ets_secondary_nhits.py `
  --input data\processed\eu_ets\eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv `
  --power-selection-json data\processed\eu_ets\power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json `
  --output-dir artifacts_experiments\tonight_2026_06_24\nhits_balanced_price15_fund30_input70_test_seed23 `
  --split test `
  --horizon 5 `
  --input-size 70 `
  --max-steps 600 `
  --seed 23
```

---

## Task 6: Result Summary And Guardrails

**Files:**
- Write: `artifacts_experiments/tonight_2026_06_24/summary.md`

- [ ] **Step 1: Aggregate NHITS metrics**

Run:

```powershell
@'
from pathlib import Path
import pandas as pd
root = Path("artifacts_experiments/tonight_2026_06_24")
rows = []
for path in root.glob("nhits_*/nhits_secondary_*_metrics.csv"):
    frame = pd.read_csv(path)
    frame["run_name"] = path.parent.name
    rows.append(frame)
out = pd.concat(rows, ignore_index=True)
out.to_csv(root / "nhits_all_metrics.csv", index=False)
print(out[out["horizon"].eq("overall")].sort_values(["split", "mae"])[["split", "run_name", "mae", "rmse", "smape"]].to_string(index=False))
'@ | .venv\Scripts\python.exe -
```

Expected: `nhits_all_metrics.csv` is written.

- [ ] **Step 2: Write summary**

Create `artifacts_experiments/tonight_2026_06_24/summary.md` with this structure:

```markdown
# Tonight EU ETS XGBoost And NHITS Summary

## Inputs
- Carbon target:
- Power fundamentals input:
- Feature selection JSONs:

## XGBoost Screening
- Best validation run:
- Best test run:
- Whether fundamentals helped:

## NHITS Validation
- Best input_size=35 run:
- Best input_size=70 run:
- Whether input_size=120 was skipped:

## Final Test
- Final selected model:
- Test MAE/RMSE/SMAPE:
- Horizon-specific notes:

## Interpretation
- Electricity fundamentals:
- Price features:
- NHITS window length:
- Next run:
```

- [ ] **Step 3: Check no orphan training process**

Run:

```powershell
Get-CimInstance Win32_Process |
  Where-Object { $_.CommandLine -like '*train_eu_ets_secondary_nhits.py*' -or $_.CommandLine -like '*run_tree_power_baselines.py*' } |
  Select-Object ProcessId,CommandLine |
  Format-List
```

Expected after all runs finish: no model-training process remains except the verification command itself.

---

## Success Criteria

- [ ] XGBoost auction, price top30, combined top30, fundamental top30, and balanced45 runs finish for validation/test.
- [ ] NHITS smoke run finishes.
- [ ] NHITS validation runs finish for auction, price top30, combined top30, fundamental top30, and balanced45 at `input_size=35`.
- [ ] NHITS `input_size=70` runs finish for at most two validation winners.
- [ ] Final NHITS test run finishes for the validation-selected candidate.
- [ ] Multi-seed test runs finish only if runtime remains.
- [ ] All metrics are under `artifacts_experiments/tonight_2026_06_24/`.
- [ ] `summary.md` states that test metrics were not used for feature/window selection.

## Stop Conditions

- Stop NHITS if `torch` or `neuralforecast` is missing.
- Stop the window grid if all feature-selected NHITS runs are clearly worse than auction-only on validation.
- Skip `input_size=120` unless `input_size=70` gives a clear validation gain.
- Do not upload to AutoDL tonight.
- Do not add `data/`, `.tmp/`, or `artifacts_experiments/` to git.
