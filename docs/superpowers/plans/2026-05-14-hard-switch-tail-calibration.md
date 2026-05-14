# Hard Switch Tail Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline Phase2 experiment that treats hard-switch/raw expert outputs as the primary baseline and applies frozen upper-tail calibration to q90/q95/q99 without changing q50 or the main PJM pipeline.

**Architecture:** Add one standalone script under `scripts/experiments/` plus a focused pytest file. The script reuses Phase1.1 input discovery, raw-y replacement, hard-switch generation, quantile repair, and metric helpers from the existing offline morphing/triage scripts; it writes a separate artifact directory and never trains models or mutates pipeline configs.

**Tech Stack:** Python 3.12, pandas, numpy, parquet via existing environment, pytest. Run in this worktree with WSL Python: `cd /mnt/d/pjm_remaster_spike_score_v2 && PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python ...`.

---

## Scope And Non-Goals

This is Phase2 for the score-gated quantile morphing branch after Phase1.2 downgraded smooth morphing as the main line.

Implement only:
- `raw_only`
- `hard_switch_daily`
- `hard_switch_hourly`
- `hard_switch_max_daily_hourly`
- `selected_morph` as conservative baseline
- `raw_only + tail_calibration`
- `hard_switch_daily + tail_calibration`
- `hard_switch_hourly + tail_calibration`
- `hard_switch_max_daily_hourly + tail_calibration`

Do not implement:
- controlled extrapolation or `weight > 1`
- separate spike amplitude model
- full CQR pipeline
- retrieval
- bidding proxy
- training/backtesting
- main pipeline integration
- new q-scale templates
- test-driven parameter selection

The calibration must only use `validation_calib` to fit offsets and `validation_select` to choose the best frozen candidate. Test is apply-only.

---

## File Structure

- Create: `scripts/experiments/run_hard_switch_tail_calibration.py`
  - Offline CLI.
  - Loads Phase1.1 `best_params.json` and input prediction paths.
  - Reconstructs raw, selected morph, and hard-switch method frames.
  - Fits additive upper-tail calibration offsets on `validation_calib`.
  - Selects method/calibration candidate on `validation_select`.
  - Applies frozen best params to test.
  - Writes Phase2 artifacts.

- Create: `tests/test_hard_switch_tail_calibration.py`
  - Unit tests for tail calibration fit/apply, no q50 movement, quantile repair, validation/test separation, objective guards, and output contract.

- Reuse, do not modify unless a narrow bug is found:
  - `scripts/experiments/run_score_gated_quantile_morphing.py`
  - `scripts/experiments/run_score_gated_quantile_morphing_triage.py`

- Output directory default:
  - `/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513/hard_switch_tail_calibration`

Expected outputs:
- `calibration_candidates_validation_select.csv`
- `test_metrics.csv`
- `scorecard.csv`
- `tail_calibration_params.json`
- `repair_stats.csv`
- `hard_switch_tail_calibrated_validation_select.parquet`
- `hard_switch_tail_calibrated_test.parquet`
- `raw_tail_calibrated_validation_select.parquet`
- `raw_tail_calibrated_test.parquet`
- `REPORT.md`

---

## Data Contracts

Inputs come from Phase1.1 `best_params.json.input_files`:
- `winsor_validation`
- `winsor_test`
- `raw_validation`
- `raw_test`
- `feature_store`

The script must:
- Fail fast if any input file is missing.
- Replace every prediction `y` with raw truth from `feature_store`.
- Require exact `ds + quantile` alignment between raw and winsor predictions.
- Require quantiles used for calibration to exist: `0.50`, `0.90`, `0.95`, `0.99`.
- Split validation by time using existing `morph.split_validation_calib_select()`.
- Never fit or select anything from test.
- Preserve `q50` exactly for all calibrated outputs.
- Apply monotonic repair after calibration and record repair stats.

---

## Tail Calibration Design

Use additive offsets for upper quantiles only:

```text
calibrated_q(ds) = base_q(ds) + gate_multiplier(ds) * offset_q
```

Where:
- `q` is one of `0.90`, `0.95`, `0.99`.
- `offset_q >= 0`.
- q50 and lower quantiles are unchanged.
- `gate_multiplier` is one of:
  - `global`: always `1.0`
  - `daily`: selected daily gate from frozen Phase1.1 thresholds
  - `hourly`: selected hourly gate from frozen Phase1.1 thresholds
  - `max_daily_hourly`: max of selected daily and hourly gates
  - `hard`: `1.0` only when the hard-switch gate is active, else `0.0`

Fit offsets on validation_calib from positive residuals:

```text
residual_q = max(0, y - y_pred_q)
offset_q = quantile(residual_q, residual_quantile)
```

Candidate `residual_quantile` grid:
- `0.50`
- `0.70`
- `0.85`
- `0.90`

Candidate methods:
- `raw_only`
- `hard_switch_daily`
- `hard_switch_hourly`
- `hard_switch_max_daily_hourly`

Candidate gate multipliers:
- for `raw_only`: `global`, `daily`, `hourly`, `max_daily_hourly`
- for hard switch methods: matching hard gate and `max_daily_hourly`

The first implementation must keep offset fitting simple and frozen. Do not tune offsets directly on validation_select.

---

## Selection Objective

Compute candidate metrics on `validation_select`.

Guard metrics:
- `normal_day_q50_mae`
- `normal_day_pinball`
- `normal_day_width_98_mean`
- `coverage_98`

Tail target metrics:
- `pinball_q90_q95_q99`
- `q99_underprediction_mean`
- `q99_underprediction_max`
- `coverage_98`
- `interval_width_98_mean`

Reference baselines:
- `selected_morph`
- uncalibrated version of the same base method
- `raw_only`
- `hard_switch_daily`

Objective:

```text
objective =
  1.0 * pinball_q90_q95_q99
  + 0.20 * q99_underprediction_mean
  + 0.05 * q99_underprediction_max
  + coverage_penalty
  + normal_pinball_guard_penalty
  + normal_width_guard_penalty
```

Penalties:

```text
coverage_penalty =
  10.0 * max(0, 0.94 - coverage_98)
  + 4.0 * max(0, coverage_98 - 0.995)

normal_pinball_guard_penalty =
  5.0 * max(0, normal_day_pinball - selected_morph_normal_day_pinball * 1.03)

normal_width_guard_penalty =
  0.5 * max(0, normal_day_width_98_mean - selected_morph_normal_day_width_98_mean * 1.10)
```

Rationale:
- Undercoverage is worse than mild overcoverage.
- Overcoverage still matters because inflated tails can fake coverage wins.
- Normal-day q50 should not move; normal-day pinball/width guard catches tail bloat.
- `selected_morph` is the conservative baseline, so guard tolerances are relative to it.

---

## Task 1: Add Tail Calibration Unit Tests

**Files:**
- Create: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Write synthetic fixture and import helper**

Create the file with this content:

```python
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "experiments" / "run_hard_switch_tail_calibration.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_hard_switch_tail_calibration", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _context() -> pd.DataFrame:
    rows = []
    for ts in pd.date_range("2026-01-01", periods=6 * 24, freq="h"):
        high = ts.day in {4, 5, 6} and ts.hour in {16, 17, 18}
        y = 35.0 + 0.4 * ts.hour + (120.0 if high else 0.0)
        rows.append(
            {
                "ds": ts,
                "y": y,
                "spike_occurrence_score": 0.92 if high else 0.20 + 0.01 * ts.hour,
                "spike_magnitude_score": 0.85 if high else 0.08,
            }
        )
    return pd.DataFrame(rows)


def _prediction_frame(method: str) -> pd.DataFrame:
    rows = []
    for row in _context().itertuples(index=False):
        y = float(row.y)
        high = y > 100.0
        if method == "raw_only":
            center = y - (20.0 if high else 4.0)
            tail = 35.0 if high else 16.0
        elif method.startswith("hard_switch"):
            center = y - (18.0 if high else 4.5)
            tail = 34.0 if high else 15.0
        else:
            center = y - (34.0 if high else 3.5)
            tail = 22.0 if high else 14.0
        for quantile, offset in [
            (0.01, -24.0),
            (0.05, -18.0),
            (0.10, -11.0),
            (0.50, 0.0),
            (0.90, 10.0),
            (0.95, 16.0),
            (0.99, tail),
        ]:
            rows.append(
                {
                    "ds": row.ds,
                    "quantile": quantile,
                    "y": y,
                    "y_pred": center + offset,
                    "model": method,
                    "split": "validation",
                    "seed": 7,
                    "metadata": json.dumps({"forecast_day": str(row.ds.floor("D"))}),
                    "spike_occurrence_score": row.spike_occurrence_score,
                    "spike_magnitude_score": row.spike_magnitude_score,
                }
            )
    return pd.DataFrame(rows)
```

- [ ] **Step 2: Run the import test and verify it fails**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: FAIL with `FileNotFoundError` because `scripts/experiments/run_hard_switch_tail_calibration.py` does not exist.

---

## Task 2: Implement Script Skeleton And Core Dataclasses

**Files:**
- Create: `scripts/experiments/run_hard_switch_tail_calibration.py`
- Modify: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Add tests for candidate dataclasses and required quantiles**

Append to `tests/test_hard_switch_tail_calibration.py`:

```python
def test_require_tail_quantiles_accepts_needed_grid() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")

    quantiles = module.require_tail_quantiles(frame)

    assert quantiles == [0.5, 0.9, 0.95, 0.99]


def test_require_tail_quantiles_rejects_missing_q99() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")
    frame = frame.loc[~np.isclose(frame["quantile"], 0.99)].copy()

    try:
        module.require_tail_quantiles(frame)
    except ValueError as exc:
        assert "Required quantile 0.99 is missing" in str(exc)
    else:
        raise AssertionError("missing q99 should fail")
```

- [ ] **Step 2: Run tests and verify the new failure**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: FAIL with missing module or missing `require_tail_quantiles`.

- [ ] **Step 3: Implement script skeleton**

Create `scripts/experiments/run_hard_switch_tail_calibration.py`:

```python
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (SCRIPT_DIR, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_score_gated_quantile_morphing as morph
import run_score_gated_quantile_morphing_triage as triage


DEFAULT_PHASE1_DIR = Path("/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513")
DEFAULT_OUTPUT_DIR = DEFAULT_PHASE1_DIR / "hard_switch_tail_calibration"
TAIL_QUANTILES = (0.90, 0.95, 0.99)
REQUIRED_QUANTILES = (0.50, 0.90, 0.95, 0.99)
RESIDUAL_QUANTILE_GRID = (0.50, 0.70, 0.85, 0.90)
RISK_COLUMNS = morph.RISK_COLUMNS


@dataclass(frozen=True)
class TailCalibrationParams:
    base_method: str
    calibrated_method: str
    gate_multiplier: str
    residual_quantile: float
    offsets: dict[str, float]


def require_tail_quantiles(frame: pd.DataFrame) -> list[float]:
    present = sorted(float(value) for value in frame["quantile"].dropna().unique())
    for quantile in REQUIRED_QUANTILES:
        if not any(math.isclose(value, quantile, rel_tol=0.0, abs_tol=1e-9) for value in present):
            raise ValueError(f"Required quantile {quantile} is missing")
    return [float(value) for value in REQUIRED_QUANTILES]


def finite_optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline hard-switch tail calibration experiment.")
    parser.add_argument("--phase1-dir", default=str(DEFAULT_PHASE1_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()
    run(Path(args.phase1_dir), Path(args.output_dir))


def run(phase1_dir: Path, output_dir: Path) -> None:
    raise NotImplementedError("Phase2 implementation tasks are not complete yet.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and verify current tests pass**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: PASS for the current tests.

---

## Task 3: Fit And Apply Upper-Tail Offsets

**Files:**
- Modify: `scripts/experiments/run_hard_switch_tail_calibration.py`
- Modify: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Add tests for offset fitting and q50 preservation**

Append:

```python
def test_fit_tail_offsets_uses_positive_residuals_only() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")

    offsets = module.fit_tail_offsets(frame, residual_quantile=0.70)

    assert set(offsets) == {"0.9", "0.95", "0.99"}
    assert all(value >= 0.0 for value in offsets.values())
    assert offsets["0.99"] <= offsets["0.9"] + 50.0


def test_apply_tail_calibration_changes_only_tail_quantiles_and_preserves_q50() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")
    original_q50 = frame.loc[np.isclose(frame["quantile"], 0.50), ["ds", "y_pred"]].copy()
    params = module.TailCalibrationParams(
        base_method="raw_only",
        calibrated_method="raw_only_tail_calibrated",
        gate_multiplier="global",
        residual_quantile=0.70,
        offsets={"0.9": 2.0, "0.95": 4.0, "0.99": 8.0},
    )

    calibrated, repair = module.apply_tail_calibration(frame, params, split_name="validation_select")

    new_q50 = calibrated.loc[np.isclose(calibrated["quantile"], 0.50), ["ds", "y_pred"]].copy()
    pd.testing.assert_frame_equal(original_q50.reset_index(drop=True), new_q50.reset_index(drop=True))
    assert calibrated.loc[np.isclose(calibrated["quantile"], 0.99), "y_pred"].mean() > frame.loc[np.isclose(frame["quantile"], 0.99), "y_pred"].mean()
    assert repair["crossing_after_count"] == 0
    assert calibrated["model"].eq("raw_only_tail_calibrated").all()
```

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: FAIL with missing `fit_tail_offsets` or `apply_tail_calibration`.

- [ ] **Step 3: Implement offset fitting and application**

Add below `finite_optional_float`:

```python
def quantile_key(quantile: float) -> str:
    return f"{float(quantile):g}"


def fit_tail_offsets(frame: pd.DataFrame, *, residual_quantile: float) -> dict[str, float]:
    require_tail_quantiles(frame)
    offsets: dict[str, float] = {}
    for quantile in TAIL_QUANTILES:
        sub = frame.loc[np.isclose(frame["quantile"].astype(float), quantile)].copy()
        residual = (sub["y"].astype(float) - sub["y_pred"].astype(float)).clip(lower=0.0)
        offsets[quantile_key(quantile)] = float(residual.quantile(float(residual_quantile)))
    return offsets


def gate_multiplier_series(frame: pd.DataFrame, gate_multiplier: str) -> pd.Series:
    context = triage.add_risk_columns(frame)
    values = pd.Series(1.0, index=context["ds"])
    if gate_multiplier == "global":
        return values
    if gate_multiplier == "daily":
        return pd.Series(context["selected_daily_gate"].fillna(1.0).to_numpy(dtype=float), index=context["ds"])
    if gate_multiplier == "hourly":
        return pd.Series(context["selected_hourly_gate"].fillna(1.0).to_numpy(dtype=float), index=context["ds"])
    if gate_multiplier == "max_daily_hourly":
        daily = context["selected_daily_gate"].fillna(0.0).to_numpy(dtype=float)
        hourly = context["selected_hourly_gate"].fillna(0.0).to_numpy(dtype=float)
        return pd.Series(np.maximum(daily, hourly), index=context["ds"])
    if gate_multiplier == "hard":
        return pd.Series(1.0, index=context["ds"])
    raise ValueError(f"Unsupported gate_multiplier: {gate_multiplier}")


def apply_tail_calibration(
    frame: pd.DataFrame,
    params: TailCalibrationParams,
    *,
    split_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    require_tail_quantiles(frame)
    output = frame.copy()
    output["ds"] = pd.to_datetime(output["ds"])
    multipliers = gate_multiplier_series(output, params.gate_multiplier)
    for quantile in TAIL_QUANTILES:
        key = quantile_key(quantile)
        mask = np.isclose(output["quantile"].astype(float), quantile)
        additions = output.loc[mask, "ds"].map(multipliers).astype(float) * float(params.offsets.get(key, 0.0))
        output.loc[mask, "y_pred"] = output.loc[mask, "y_pred"].astype(float).to_numpy() + additions.to_numpy()
    output["model"] = params.calibrated_method
    repaired, repair = morph.repair_monotonic_quantiles(output, method_name=params.calibrated_method, split_name=split_name)
    repair["base_method"] = params.base_method
    repair["gate_multiplier"] = params.gate_multiplier
    repair["residual_quantile"] = params.residual_quantile
    return repaired, repair
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: PASS for tests written so far.

---

## Task 4: Build Hard-Switch Method Frames

**Files:**
- Modify: `scripts/experiments/run_hard_switch_tail_calibration.py`
- Modify: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Add tests for hard-switch candidates**

Append:

```python
def test_hard_switch_candidate_params_include_daily_hourly_and_max() -> None:
    module = _load_script_module()
    selected = {
        "day_threshold_quantile": 0.7,
        "day_threshold_value": 0.8,
        "hour_threshold_quantile": 0.7,
        "hour_threshold_value": 0.7,
        "k": 2.0,
    }

    params = module.hard_switch_candidate_params(selected)
    methods = {item.method for item in params}

    assert {"hard_switch_daily", "hard_switch_hourly", "hard_switch_max_daily_hourly"} <= methods
    assert all(item.hard_switch for item in params)


def test_build_base_frames_contains_raw_selected_and_hard_switches() -> None:
    module = _load_script_module()
    winsor = _prediction_frame("selected_morph")
    raw = _prediction_frame("raw_only")
    selected_params = {
        "method": "uniform_morph_max_daily_hourly",
        "gate_type": "max_daily_hourly",
        "day_threshold_quantile": 0.7,
        "day_threshold_value": 0.8,
        "hour_threshold_quantile": 0.7,
        "hour_threshold_value": 0.7,
        "k": 2.0,
        "q_scale_template": "uniform",
        "hard_switch": False,
    }

    frames, repairs = module.build_base_frames(winsor, raw, selected_params, split_name="validation_select")

    assert {"raw_only", "selected_morph", "hard_switch_daily", "hard_switch_hourly", "hard_switch_max_daily_hourly"} <= set(frames)
    assert repairs["hard_switch_daily"]["crossing_after_count"] == 0
```

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: FAIL with missing `hard_switch_candidate_params`.

- [ ] **Step 3: Implement hard-switch frame generation**

Add:

```python
def selected_params_from_dict(payload: dict[str, Any]) -> morph.CandidateParams:
    return morph.CandidateParams(
        method=str(payload["method"]),
        gate_type=str(payload["gate_type"]),
        day_threshold_quantile=finite_optional_float(payload.get("day_threshold_quantile")),
        day_threshold_value=finite_optional_float(payload.get("day_threshold_value")),
        hour_threshold_quantile=finite_optional_float(payload.get("hour_threshold_quantile")),
        hour_threshold_value=finite_optional_float(payload.get("hour_threshold_value")),
        k=float(payload.get("k", 2.0)),
        q_scale_template=str(payload.get("q_scale_template", "uniform")),
        hard_switch=bool(payload.get("hard_switch", False)),
    )


def hard_switch_candidate_params(selected_params: dict[str, Any]) -> list[morph.CandidateParams]:
    day_threshold_quantile = finite_optional_float(selected_params.get("day_threshold_quantile"))
    day_threshold_value = finite_optional_float(selected_params.get("day_threshold_value"))
    hour_threshold_quantile = finite_optional_float(selected_params.get("hour_threshold_quantile"))
    hour_threshold_value = finite_optional_float(selected_params.get("hour_threshold_value"))
    k = float(selected_params.get("k", 2.0))
    return [
        morph.CandidateParams(
            method="hard_switch_daily",
            gate_type="daily",
            day_threshold_quantile=day_threshold_quantile,
            day_threshold_value=day_threshold_value,
            k=k,
            q_scale_template="uniform",
            hard_switch=True,
        ),
        morph.CandidateParams(
            method="hard_switch_hourly",
            gate_type="hourly",
            hour_threshold_quantile=hour_threshold_quantile,
            hour_threshold_value=hour_threshold_value,
            k=k,
            q_scale_template="uniform",
            hard_switch=True,
        ),
        morph.CandidateParams(
            method="hard_switch_max_daily_hourly",
            gate_type="max_daily_hourly",
            day_threshold_quantile=day_threshold_quantile,
            day_threshold_value=day_threshold_value,
            hour_threshold_quantile=hour_threshold_quantile,
            hour_threshold_value=hour_threshold_value,
            k=k,
            q_scale_template="uniform",
            hard_switch=True,
        ),
    ]


def build_base_frames(
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    selected_params_payload: dict[str, Any],
    *,
    split_name: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    frames: dict[str, pd.DataFrame] = {
        "raw_only": raw.assign(model="raw_only"),
    }
    repairs: dict[str, dict[str, Any]] = {}
    selected_params = selected_params_from_dict(selected_params_payload)
    selected, selected_repair = morph.apply_candidate(winsor, raw, selected_params, split_name=split_name)
    frames["selected_morph"] = selected
    repairs["selected_morph"] = selected_repair
    for params in hard_switch_candidate_params(selected_params_payload):
        frame, repair = morph.apply_candidate(winsor, raw, params, split_name=split_name)
        frames[params.method] = frame
        repairs[params.method] = repair
    return frames, repairs
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: PASS for tests written so far.

---

## Task 5: Candidate Generation, Metrics, And Objective

**Files:**
- Modify: `scripts/experiments/run_hard_switch_tail_calibration.py`
- Modify: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Add tests for candidate generation and objective guards**

Append:

```python
def test_generate_calibration_candidates_keeps_raw_and_hard_switch_methods() -> None:
    module = _load_script_module()
    frames = {
        "raw_only": _prediction_frame("raw_only"),
        "hard_switch_daily": _prediction_frame("hard_switch_daily"),
        "selected_morph": _prediction_frame("selected_morph"),
    }

    candidates = module.generate_calibration_candidates(frames, residual_quantile_grid=(0.5,))
    names = {candidate.calibrated_method for candidate in candidates}

    assert "raw_only_tail_calibrated" in names
    assert "hard_switch_daily_tail_calibrated" in names
    assert all("selected_morph" not in candidate.base_method for candidate in candidates)


def test_selection_objective_penalizes_normal_width_bloat() -> None:
    module = _load_script_module()
    baseline = {
        "normal_day_pinball": 2.0,
        "normal_day_width_98_mean": 20.0,
    }
    good = {
        "pinball_q90_q95_q99": 3.0,
        "q99_underprediction_mean": 4.0,
        "q99_underprediction_max": 12.0,
        "coverage_98": 0.96,
        "normal_day_pinball": 2.0,
        "normal_day_width_98_mean": 21.0,
    }
    bloated = dict(good, normal_day_width_98_mean=40.0)

    assert module.selection_objective(good, baseline)["objective"] < module.selection_objective(bloated, baseline)["objective"]
```

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: FAIL with missing candidate/objective functions.

- [ ] **Step 3: Implement candidate generation and objective**

Add:

```python
def generate_calibration_candidates(
    frames: dict[str, pd.DataFrame],
    *,
    residual_quantile_grid: Iterable[float] = RESIDUAL_QUANTILE_GRID,
) -> list[TailCalibrationParams]:
    candidates: list[TailCalibrationParams] = []
    method_gate_options = {
        "raw_only": ("global", "daily", "hourly", "max_daily_hourly"),
        "hard_switch_daily": ("hard", "max_daily_hourly"),
        "hard_switch_hourly": ("hard", "max_daily_hourly"),
        "hard_switch_max_daily_hourly": ("hard", "max_daily_hourly"),
    }
    for base_method, gate_options in method_gate_options.items():
        if base_method not in frames:
            continue
        for residual_quantile in residual_quantile_grid:
            offsets = fit_tail_offsets(frames[base_method], residual_quantile=float(residual_quantile))
            for gate in gate_options:
                calibrated_method = f"{base_method}_tail_calibrated"
                if gate != "global" and not (base_method.startswith("hard_switch") and gate == "hard"):
                    calibrated_method = f"{base_method}_{gate}_tail_calibrated"
                candidates.append(
                    TailCalibrationParams(
                        base_method=base_method,
                        calibrated_method=calibrated_method,
                        gate_multiplier=gate,
                        residual_quantile=float(residual_quantile),
                        offsets=offsets,
                    )
                )
    return candidates


def compute_tail_metrics(frame: pd.DataFrame) -> dict[str, float]:
    base = triage.metric_row(frame, triage.normalize_context(frame), triage.build_frozen_thresholds(triage.normalize_context(frame)), "daily_max_q95")
    return {
        "q50_mae": base["q50_mae"],
        "pinball_all": base["pinball_all"],
        "pinball_q90_q95_q99": base["pinball_q90_q95_q99"],
        "q99_underprediction_mean": base["q99_underprediction_mean"],
        "q99_underprediction_max": base["q99_underprediction_max"],
        "coverage_80": base["coverage_80"],
        "coverage_90": base["coverage_90"],
        "coverage_98": base["coverage_98"],
        "interval_width_98_mean": base["interval_width_98_mean"],
        "normal_day_pinball": base["normal_day_pinball"],
        "normal_day_q50_mae": base["normal_day_q50_mae"],
        "normal_day_width_98_mean": base["normal_day_width_98_mean"],
        "spike_day_q50_mae": base["spike_day_q50_mae"],
    }


def selection_objective(metrics: dict[str, float], selected_morph_metrics: dict[str, float]) -> dict[str, float]:
    coverage = float(metrics.get("coverage_98", float("nan")))
    coverage_penalty = 10.0 * max(0.0, 0.94 - coverage) + 4.0 * max(0.0, coverage - 0.995)
    normal_pinball_guard_penalty = 5.0 * max(
        0.0,
        float(metrics.get("normal_day_pinball", float("nan"))) - float(selected_morph_metrics["normal_day_pinball"]) * 1.03,
    )
    normal_width_guard_penalty = 0.5 * max(
        0.0,
        float(metrics.get("normal_day_width_98_mean", float("nan"))) - float(selected_morph_metrics["normal_day_width_98_mean"]) * 1.10,
    )
    objective = (
        float(metrics["pinball_q90_q95_q99"])
        + 0.20 * float(metrics["q99_underprediction_mean"])
        + 0.05 * float(metrics["q99_underprediction_max"])
        + coverage_penalty
        + normal_pinball_guard_penalty
        + normal_width_guard_penalty
    )
    return {
        "objective": float(objective),
        "coverage_penalty": float(coverage_penalty),
        "normal_pinball_guard_penalty": float(normal_pinball_guard_penalty),
        "normal_width_guard_penalty": float(normal_width_guard_penalty),
    }
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: PASS for tests written so far.

---

## Task 6: Validation Select Search

**Files:**
- Modify: `scripts/experiments/run_hard_switch_tail_calibration.py`
- Modify: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Add test for validation_select candidate search**

Append:

```python
def test_select_best_calibration_uses_calib_offsets_and_select_metrics() -> None:
    module = _load_script_module()
    calib_frames = {
        "raw_only": _prediction_frame("raw_only"),
        "hard_switch_daily": _prediction_frame("hard_switch_daily"),
        "selected_morph": _prediction_frame("selected_morph"),
    }
    select_frames = {
        "raw_only": _prediction_frame("raw_only"),
        "hard_switch_daily": _prediction_frame("hard_switch_daily"),
        "selected_morph": _prediction_frame("selected_morph"),
    }

    best, grid, calibrated_frames, repairs = module.select_best_calibration(
        calib_frames,
        select_frames,
        residual_quantile_grid=(0.5, 0.7),
        split_name="validation_select",
    )

    assert best.base_method in {"raw_only", "hard_switch_daily"}
    assert not grid.empty
    assert best.calibrated_method in calibrated_frames
    assert best.calibrated_method in repairs
    assert grid["split"].eq("validation_select").all()
```

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: FAIL with missing `select_best_calibration`.

- [ ] **Step 3: Implement selection**

Add:

```python
def select_best_calibration(
    calib_frames: dict[str, pd.DataFrame],
    select_frames: dict[str, pd.DataFrame],
    *,
    residual_quantile_grid: Iterable[float] = RESIDUAL_QUANTILE_GRID,
    split_name: str,
) -> tuple[TailCalibrationParams, pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    selected_morph_metrics = compute_tail_metrics(select_frames["selected_morph"])
    candidates = generate_calibration_candidates(calib_frames, residual_quantile_grid=residual_quantile_grid)
    calibrated_frames: dict[str, pd.DataFrame] = {}
    repairs: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    best: TailCalibrationParams | None = None
    best_objective = float("inf")
    for params in candidates:
        frame, repair = apply_tail_calibration(select_frames[params.base_method], params, split_name=split_name)
        metrics = compute_tail_metrics(frame)
        objective = selection_objective(metrics, selected_morph_metrics)
        row = {
            "split": split_name,
            **asdict(params),
            **metrics,
            **objective,
            **{f"repair_{key}": value for key, value in repair.items() if key not in {"method", "split"}},
        }
        rows.append(row)
        calibrated_frames[params.calibrated_method] = frame
        repairs[params.calibrated_method] = repair
        if objective["objective"] < best_objective:
            best_objective = objective["objective"]
            best = params
    if best is None:
        raise RuntimeError("No tail calibration candidate was generated.")
    grid = pd.DataFrame(rows).sort_values(["objective", "calibrated_method"]).reset_index(drop=True)
    return best, grid, calibrated_frames, repairs
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: PASS for tests written so far.

---

## Task 7: CLI Integration And Artifact Writing

**Files:**
- Modify: `scripts/experiments/run_hard_switch_tail_calibration.py`
- Modify: `tests/test_hard_switch_tail_calibration.py`

- [ ] **Step 1: Add output contract test using temp Phase1 dir**

Append:

```python
def test_run_writes_phase2_artifacts(tmp_path: Path) -> None:
    module = _load_script_module()
    phase1_dir = tmp_path / "phase1"
    phase1_dir.mkdir()
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    feature = _context()
    feature_path = input_dir / "feature_store.parquet"
    feature.to_parquet(feature_path, index=False)
    for name, method in [
        ("winsor_validation", "selected_morph"),
        ("winsor_test", "selected_morph"),
        ("raw_validation", "raw_only"),
        ("raw_test", "raw_only"),
    ]:
        path = input_dir / f"{name}.parquet"
        _prediction_frame(method).to_parquet(path, index=False)
    payload = {
        "selected_params": {
            "method": "uniform_morph_max_daily_hourly",
            "gate_type": "max_daily_hourly",
            "day_threshold_quantile": 0.7,
            "day_threshold_value": 0.8,
            "hour_threshold_quantile": 0.7,
            "hour_threshold_value": 0.7,
            "k": 2.0,
            "q_scale_template": "uniform",
            "hard_switch": False,
        },
        "input_files": {
            "winsor_validation": str(input_dir / "winsor_validation.parquet"),
            "winsor_test": str(input_dir / "winsor_test.parquet"),
            "raw_validation": str(input_dir / "raw_validation.parquet"),
            "raw_test": str(input_dir / "raw_test.parquet"),
            "feature_store": str(feature_path),
        },
    }
    (phase1_dir / "best_params.json").write_text(json.dumps(payload), encoding="utf-8")
    output_dir = tmp_path / "out"

    module.run(phase1_dir, output_dir)

    required = [
        "calibration_candidates_validation_select.csv",
        "test_metrics.csv",
        "scorecard.csv",
        "tail_calibration_params.json",
        "repair_stats.csv",
        "hard_switch_tail_calibrated_validation_select.parquet",
        "hard_switch_tail_calibrated_test.parquet",
        "raw_tail_calibrated_validation_select.parquet",
        "raw_tail_calibrated_test.parquet",
        "REPORT.md",
    ]
    for name in required:
        path = output_dir / name
        assert path.exists(), name
        assert path.stat().st_size > 0, name
```

- [ ] **Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py::test_run_writes_phase2_artifacts -q
```

Expected: FAIL because `run()` is still not implemented.

- [ ] **Step 3: Implement loading and writing helpers**

Replace `run()` and add helpers:

```python
def load_phase1_payload(phase1_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    path = phase1_dir / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase1 best_params.json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected_params = payload.get("selected_params")
    input_files = payload.get("input_files")
    if not isinstance(selected_params, dict):
        raise ValueError("best_params.json missing selected_params")
    if not isinstance(input_files, dict):
        raise ValueError("best_params.json missing input_files")
    return selected_params, {str(key): str(value) for key, value in input_files.items()}


def load_raw_context_predictions(input_files: dict[str, str]) -> dict[str, dict[str, pd.DataFrame]]:
    feature = morph.read_feature_store(Path(input_files["feature_store"]))
    result: dict[str, dict[str, pd.DataFrame]] = {}
    for split in ("validation", "test"):
        winsor = morph.replace_with_raw_context(
            morph.read_prediction(Path(input_files[f"winsor_{split}"]), f"winsor {split}"),
            feature,
            label=f"winsor {split}",
        )
        raw = morph.replace_with_raw_context(
            morph.read_prediction(Path(input_files[f"raw_{split}"]), f"raw {split}"),
            feature,
            label=f"raw {split}",
        )
        morph.validate_aligned_predictions(winsor, raw, label=split)
        result[split] = {"winsor": winsor, "raw": raw}
    return result


def strict_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return strict_json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(strict_json_value(payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def write_report(
    path: Path,
    *,
    best: TailCalibrationParams,
    validation_grid: pd.DataFrame,
    test_metrics: pd.DataFrame,
) -> None:
    best_row = validation_grid.iloc[0].to_dict()
    lines = [
        "# Hard Switch Tail Calibration Report",
        "",
        "## Executive Summary",
        "",
        f"- Selected Phase2 candidate: `{best.calibrated_method}`.",
        f"- Base method: `{best.base_method}`.",
        f"- Gate multiplier: `{best.gate_multiplier}`.",
        f"- Residual quantile: `{best.residual_quantile}`.",
        f"- Validation objective: {float(best_row['objective']):.4f}.",
        "",
        "## Test Metrics",
        "",
        test_metrics.to_markdown(index=False),
        "",
        "## Guardrails",
        "",
        "- q50 is preserved by tail calibration.",
        "- q90/q95/q99 receive non-negative additive offsets only.",
        "- validation_calib fits offsets, validation_select selects candidates, test is apply-only.",
        "- No training, retrieval, CQR, bidding proxy, or main pipeline integration is performed.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metrics_rows(frames: dict[str, pd.DataFrame], *, split_name: str) -> pd.DataFrame:
    rows = []
    for method, frame in frames.items():
        rows.append({"split": split_name, "method": method, **compute_tail_metrics(frame)})
    return pd.DataFrame(rows)


def run(phase1_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_params, input_files = load_phase1_payload(phase1_dir)
    split_inputs = load_raw_context_predictions(input_files)

    winsor_calib, winsor_select = morph.split_validation_calib_select(split_inputs["validation"]["winsor"])
    raw_calib, raw_select = morph.split_validation_calib_select(split_inputs["validation"]["raw"])

    calib_frames, calib_repairs = build_base_frames(winsor_calib, raw_calib, selected_params, split_name="validation_calib")
    select_frames, select_repairs = build_base_frames(winsor_select, raw_select, selected_params, split_name="validation_select")
    test_frames, test_repairs = build_base_frames(
        split_inputs["test"]["winsor"],
        split_inputs["test"]["raw"],
        selected_params,
        split_name="test",
    )

    best, validation_grid, select_calibrated, select_calibration_repairs = select_best_calibration(
        calib_frames,
        select_frames,
        split_name="validation_select",
    )

    test_best, test_best_repair = apply_tail_calibration(test_frames[best.base_method], best, split_name="test")

    raw_best = next(candidate for candidate in generate_calibration_candidates(calib_frames) if candidate.base_method == "raw_only")
    raw_select_calibrated, raw_select_repair = apply_tail_calibration(select_frames["raw_only"], raw_best, split_name="validation_select")
    raw_test_calibrated, raw_test_repair = apply_tail_calibration(test_frames["raw_only"], raw_best, split_name="test")

    output_frames = {
        **test_frames,
        best.calibrated_method: test_best,
        raw_best.calibrated_method: raw_test_calibrated,
    }
    test_metrics = metrics_rows(output_frames, split_name="test")
    scorecard = pd.concat(
        [
            metrics_rows({**select_frames, best.calibrated_method: select_calibrated[best.calibrated_method], raw_best.calibrated_method: raw_select_calibrated}, split_name="validation_select"),
            test_metrics,
        ],
        ignore_index=True,
    )

    repair_rows = list(calib_repairs.values()) + list(select_repairs.values()) + list(test_repairs.values())
    repair_rows.extend(select_calibration_repairs.values())
    repair_rows.extend([test_best_repair, raw_select_repair, raw_test_repair])

    validation_grid.to_csv(output_dir / "calibration_candidates_validation_select.csv", index=False)
    test_metrics.to_csv(output_dir / "test_metrics.csv", index=False)
    scorecard.to_csv(output_dir / "scorecard.csv", index=False)
    pd.DataFrame(repair_rows).to_csv(output_dir / "repair_stats.csv", index=False)
    write_json(output_dir / "tail_calibration_params.json", {"selected": asdict(best), "raw_reference": asdict(raw_best), "input_files": input_files})

    select_calibrated[best.calibrated_method].to_parquet(output_dir / "hard_switch_tail_calibrated_validation_select.parquet", index=False)
    test_best.to_parquet(output_dir / "hard_switch_tail_calibrated_test.parquet", index=False)
    raw_select_calibrated.to_parquet(output_dir / "raw_tail_calibrated_validation_select.parquet", index=False)
    raw_test_calibrated.to_parquet(output_dir / "raw_tail_calibrated_test.parquet", index=False)
    write_report(output_dir / "REPORT.md", best=best, validation_grid=validation_grid, test_metrics=test_metrics)
```

- [ ] **Step 4: Run output contract test**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py::test_run_writes_phase2_artifacts -q
```

Expected: PASS.

---

## Task 8: Run Real Phase2 Experiment

**Files:**
- Runtime outputs only under:
  - `/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513/hard_switch_tail_calibration`

- [ ] **Step 1: Run full test file**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest tests/test_hard_switch_tail_calibration.py -q
```

Expected: all tests pass.

- [ ] **Step 2: Run compatibility tests**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python -m pytest \
  tests/test_hard_switch_tail_calibration.py \
  tests/test_score_gated_quantile_morphing_triage.py \
  tests/test_score_gated_quantile_morphing.py \
  -q
```

Expected: all tests pass.

- [ ] **Step 3: Execute real Phase2 CLI**

Run:

```bash
PYTHONPATH=src /mnt/d/pjm_remaster/.venv/bin/python scripts/experiments/run_hard_switch_tail_calibration.py \
  --phase1-dir /mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513 \
  --output-dir /mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513/hard_switch_tail_calibration
```

Expected: exit code 0 and no missing file errors.

- [ ] **Step 4: Verify required outputs**

Run:

```bash
/mnt/d/pjm_remaster/.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd

out = Path("/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513/hard_switch_tail_calibration")
required = {
    "calibration_candidates_validation_select.csv": {"split", "base_method", "calibrated_method", "objective", "pinball_q90_q95_q99", "q99_underprediction_mean"},
    "test_metrics.csv": {"split", "method", "pinball_q90_q95_q99", "q99_underprediction_mean", "coverage_98", "normal_day_width_98_mean"},
    "scorecard.csv": {"split", "method", "q50_mae", "normal_day_pinball", "pinball_q90_q95_q99"},
    "tail_calibration_params.json": None,
    "repair_stats.csv": {"method", "split", "crossing_after_count"},
    "hard_switch_tail_calibrated_validation_select.parquet": None,
    "hard_switch_tail_calibrated_test.parquet": None,
    "raw_tail_calibrated_validation_select.parquet": None,
    "raw_tail_calibrated_test.parquet": None,
    "REPORT.md": None,
}
for name, columns in required.items():
    path = out / name
    if not path.exists() or path.stat().st_size <= 0:
        raise SystemExit(f"missing_or_empty {name}")
    if columns:
        df = pd.read_csv(path)
        missing = columns - set(df.columns)
        if missing:
            raise SystemExit(f"missing_columns {name}: {sorted(missing)}")
        if df.empty:
            raise SystemExit(f"empty_csv {name}")
        print(f"{name}: rows={len(df)}")
    else:
        print(f"{name}: bytes={path.stat().st_size}")
print("phase2_output_contract: ok")
PY
```

Expected: all files report rows/bytes and `phase2_output_contract: ok`.

- [ ] **Step 5: Extract headline comparison**

Run:

```bash
/mnt/d/pjm_remaster/.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd

out = Path("/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513/hard_switch_tail_calibration")
metrics = pd.read_csv(out / "test_metrics.csv")
cols = [
    "method",
    "normal_day_pinball",
    "normal_day_width_98_mean",
    "pinball_q90_q95_q99",
    "q99_underprediction_mean",
    "q99_underprediction_max",
    "coverage_98",
    "interval_width_98_mean",
]
print(metrics.loc[metrics["split"].eq("test"), cols].sort_values("pinball_q90_q95_q99").to_string(index=False))
PY
```

Expected: a sorted test metric table showing whether calibrated hard switch beats selected morph and raw-only.

---

## Task 9: Final Self-Review Checklist

- [ ] Confirm no changes were made to main pipeline files.
- [ ] Confirm no training/backtesting commands were run.
- [ ] Confirm q50 is unchanged in calibrated outputs by comparing base/calibrated q50 rows for selected best method.
- [ ] Confirm `tail_calibration_params.json` records selected candidate, raw reference, and input files.
- [ ] Confirm `repair_stats.csv` has `crossing_after_count == 0` for calibrated outputs.
- [ ] Confirm final answer reports:
  - files created/modified
  - exact commands run
  - test results
  - output directory
  - headline test comparison
  - whether Phase2 supports hard_switch + calibration or points to raw/tail-only/spike-model next

---

## Plan Self-Review

Spec coverage:
- Phase2 primary route `hard_switch + calibration`: covered by Tasks 4, 6, 7, 8.
- `raw_only + calibration` backup: covered by Tasks 5 and 7.
- `selected_morph` conservative baseline: covered by Tasks 4, 5, 6, 7.
- Tail-only calibration and q50 preservation: covered by Tasks 3 and 9.
- Validation/test separation: covered by Data Contracts and Tasks 6-8.
- No main pipeline/training/CQR/retrieval/bidding: covered by Scope and Task 9.

Placeholder scan:
- No `TBD`, `TODO`, or unspecified "add tests" steps remain.

Type consistency:
- `TailCalibrationParams`, `fit_tail_offsets`, `apply_tail_calibration`, `build_base_frames`, `select_best_calibration`, and `run` are introduced before they are used in later tasks.
