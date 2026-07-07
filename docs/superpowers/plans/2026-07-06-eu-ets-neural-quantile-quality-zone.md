# EU ETS Neural Quantile Quality Zone Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a validation-locked experiment path that finds where NHITS/NBEATSx neural quantile models are useful for EU ETS/EUA futures path forecasting.

**Architecture:** Keep the carbon work in standalone daily EU ETS experiment modules, outside the PJM hourly backtest engine. Extend the existing neural adapters and quantile baseline utilities instead of creating a second probabilistic evaluation stack. Treat "quality zone" as a pre-declared grid over horizon, interval, feature set, input window, seed stability, and market regime, selected on validation and confirmed on test.

**Tech Stack:** Python 3.12, pandas, numpy, pytest, neuralforecast NHITS/NBEATSx, existing `pjm_forecast.eu_ets_path_quantile` utilities.

---

## Quality-Zone Definition

A model cell is a candidate quality zone only if it satisfies all validation rules below:

- `mean_pinball_loss` is no worse than rolling empirical by more than 1%, or beats it.
- `winkler_score_0.10_0.90` beats residual-calibrated persistence or rolling empirical.
- `coverage_0.10_0.90` is between `0.75` and `0.85` for an 80% interval, unless Winkler improves by at least 5%.
- `quantile_crossing_rate` is below `0.02`.
- The same cell remains non-catastrophic on at least two seeds: `median_skill_mae_vs_persistence > -0.10` and `coverage_0.10_0.90 > 0.70`.

The search grid starts narrow:

- Horizons: `5`, `10`, `20`.
- Models: `nhits`, `nbeatsx`.
- Losses: `mqloss`, `huber_mqloss`.
- Quantiles: `0.10,0.50,0.90`.
- Feature sets: `auction`, `auction_ohlcv`; `auction_ohlcv_power_top30` only on shared-grid data.
- Input sizes: `7`, `14`, `21`, `35`.
- Seeds: `7` for screen; `7,13,29` for quality-zone confirmation.

Regime slices are analysis-only until validation results justify a claim:

- Low, medium, high realized volatility from trailing 20 trading days.
- Trend-up, trend-flat, trend-down from trailing 20-day price change.
- Near-auction and non-auction origin days if auction schedule columns are available.

---

## File Structure

- Modify `src/pjm_forecast/eu_ets_secondary_nhits.py`
  - Add quantile config fields to `CarbonNeuralConfig`.
  - Pass quantile fields to `NHITSModel` and `NBEATSxModel`.
  - Fix `predict_carbon_split()` so quantile predictions produce `origin x horizon x quantile` rows.

- Modify `scripts/experiments/train_eu_ets_secondary_neural.py`
  - Expose `mqloss`, `huber_mqloss`, `--quantiles`, `--loss-delta`, `--monotonicity-penalty`.
  - Write quantile-aware metrics through `quantile_metric_rows()` when prediction output has quantiles.

- Modify `src/pjm_forecast/eu_ets_path_quantile.py`
  - Add residual-calibrated persistence interval baseline.
  - Keep degenerate `path_persistence` for diagnostics only.

- Create `src/pjm_forecast/eu_ets_quality_zone.py`
  - Compare model metrics against named baselines.
  - Mark candidate quality-zone cells using the rules above.
  - Add regime labels to prediction rows using origin-time features.

- Create `src/pjm_forecast/eu_ets_scenario_paths.py`
  - Build scenario paths from marginal quantiles plus historical residual-vector copula.
  - Compute Energy Score, Variogram Score, nearest-scenario distance, terminal move coverage, max drawdown coverage, and realized volatility coverage.

- Create `scripts/experiments/run_eu_ets_neural_quantile_grid.py`
  - Generate and run the pre-declared neural quantile grid.
  - Write one manifest row per run before execution.

- Create `scripts/experiments/analyze_eu_ets_quality_zones.py`
  - Join baseline, neural, and scenario metrics.
  - Export summary tables under `artifacts_experiments/<run_name>/analysis_summary/`.

- Modify tests:
  - `tests/test_eu_ets_secondary_neural_script.py`
  - `tests/test_eu_ets_secondary_nhits.py`
  - `tests/test_eu_ets_path_quantile.py`
  - Create `tests/test_eu_ets_quality_zone.py`
  - Create `tests/test_eu_ets_scenario_paths.py`

---

### Task 1: Fix Neural Quantile Config and Prediction Expansion

**Files:**
- Modify: `src/pjm_forecast/eu_ets_secondary_nhits.py`
- Modify: `scripts/experiments/train_eu_ets_secondary_neural.py`
- Test: `tests/test_eu_ets_secondary_neural_script.py`
- Test: `tests/test_eu_ets_secondary_nhits.py`

- [ ] **Step 1: Add failing config test**

Add this test to `tests/test_eu_ets_secondary_neural_script.py`:

```python
def test_carbon_neural_builder_passes_quantile_options(monkeypatch) -> None:
    import pjm_forecast.eu_ets_secondary_nhits as module

    captured = {}

    class FakeNBEATSxModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.name = kwargs["name"]
            self.hist_exog_list = kwargs["hist_exog_list"]
            self.futr_exog_list = kwargs["futr_exog_list"]

    monkeypatch.setattr(module, "NBEATSxModel", FakeNBEATSxModel)

    config = module.CarbonNeuralConfig(
        model_family="nbeatsx",
        loss_name="mqloss",
        quantiles=(0.1, 0.5, 0.9),
        quantile_weights=(1.0, 1.0, 1.0),
        monotonicity_penalty=0.05,
        max_steps=1,
    )

    module.build_carbon_neural_model(config)

    assert captured["loss_name"] == "mqloss"
    assert captured["quantiles"] == [0.1, 0.5, 0.9]
    assert captured["quantile_weights"] == [1.0, 1.0, 1.0]
    assert captured["monotonicity_penalty"] == 0.05
```

- [ ] **Step 2: Run the failing config test**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_neural_script.py::test_carbon_neural_builder_passes_quantile_options -q
```

Expected: FAIL because `CarbonNeuralConfig` does not accept `quantiles`.

- [ ] **Step 3: Add quantile fields to config and model builders**

Modify `CarbonNHITSConfig` in `src/pjm_forecast/eu_ets_secondary_nhits.py`:

```python
    loss_delta: float = 1.0
    quantiles: tuple[float, ...] = ()
    quantile_weights: tuple[float, ...] = ()
    quantile_deltas: tuple[float, ...] = ()
    monotonicity_penalty: float = 0.0
```

Add these keyword arguments to both `build_nhits_model()` and `build_nbeatsx_model()`:

```python
        loss_delta=config.loss_delta,
        quantiles=list(config.quantiles),
        quantile_weights=list(config.quantile_weights),
        quantile_deltas=list(config.quantile_deltas),
        monotonicity_penalty=config.monotonicity_penalty,
```

- [ ] **Step 4: Run the config test**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_neural_script.py::test_carbon_neural_builder_passes_quantile_options -q
```

Expected: PASS.

- [ ] **Step 5: Add failing prediction-expansion test**

Add this test to `tests/test_eu_ets_secondary_nhits.py`:

```python
def test_predict_carbon_split_expands_quantile_rows() -> None:
    import pandas as pd
    from pjm_forecast.eu_ets_secondary_nhits import predict_carbon_split

    class FakeQuantileModel:
        h = 2
        freq = "D"
        hist_exog_list = []
        futr_exog_list = []

        def predict(self, history_df, future_df):
            rows = []
            for ds in future_df["ds"]:
                for quantile, offset in [(0.1, -1.0), (0.5, 0.0), (0.9, 1.0)]:
                    rows.append({"ds": ds, "quantile": quantile, "y_pred": 100.0 + offset})
            return pd.DataFrame(rows)

    frame = pd.DataFrame(
        {
            "unique_id": ["EUA"] * 5,
            "actual_ds": pd.date_range("2024-01-01", periods=5, freq="D"),
            "ds": pd.date_range("2000-01-01", periods=5, freq="D"),
            "split": ["train", "test", "test", "test", "test"],
            "y": [10.0, 11.0, 12.0, 13.0, 14.0],
        }
    )

    predictions = predict_carbon_split(
        FakeQuantileModel(),
        frame,
        split="test",
        horizon=2,
        model_name="fake_quantile",
        seed=7,
        max_origins=1,
    )

    assert len(predictions) == 6
    assert predictions["horizon"].tolist() == [1, 1, 1, 2, 2, 2]
    assert predictions["quantile"].tolist() == [0.1, 0.5, 0.9, 0.1, 0.5, 0.9]
    assert predictions["y"].tolist() == [12.0, 12.0, 12.0, 13.0, 13.0, 13.0]
```

- [ ] **Step 6: Run the failing prediction-expansion test**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_nhits.py::test_predict_carbon_split_expands_quantile_rows -q
```

Expected: FAIL because the current `zip(prediction, future_full)` path only writes `horizon` rows.

- [ ] **Step 7: Replace row zip with quantile-safe expansion**

In `predict_carbon_split()`, replace the loop over `zip(prediction.itertuples(), future_full.itertuples())` with this structure:

```python
        prediction = prediction.sort_values(["ds", "quantile"], na_position="last").reset_index(drop=True)
        future_full = future_full.sort_values("ds").reset_index(drop=True)
        future_by_ds = {pd.Timestamp(row.ds): row for row in future_full.itertuples(index=False)}
        horizon_by_ds = {pd.Timestamp(row.ds): step for step, row in enumerate(future_full.itertuples(index=False), start=1)}
        for pred_row in prediction.itertuples(index=False):
            pred_ds = pd.Timestamp(pred_row.ds)
            future_row = future_by_ds[pred_ds]
            rows.append(
                {
                    "origin_ds": origin_row["actual_ds"],
                    "target_ds": future_row.actual_ds,
                    "ds": future_row.actual_ds,
                    "origin_y": float(origin_row.y),
                    "y": float(future_row.y),
                    "y_pred": float(pred_row.y_pred),
                    "horizon": int(horizon_by_ds[pred_ds]),
                    "model": model_name,
                    "split": split,
                    "seed": seed,
                    "quantile": pred_row.quantile,
                    "metadata": prediction_metadata(pd.Timestamp(origin_row["actual_ds"])),
                    "train_rows": int(len(history_full)),
                }
            )
```

- [ ] **Step 8: Run focused neural tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_neural_script.py tests/test_eu_ets_secondary_nhits.py -q
```

Expected: PASS.

---

### Task 2: Expose Neural Quantile CLI and Quantile Metrics

**Files:**
- Modify: `scripts/experiments/train_eu_ets_secondary_neural.py`
- Test: `tests/test_eu_ets_secondary_neural_script.py`

- [ ] **Step 1: Add failing parser test**

Add this test to `tests/test_eu_ets_secondary_neural_script.py`:

```python
def test_parse_quantile_list_accepts_comma_values() -> None:
    from scripts.experiments.train_eu_ets_secondary_neural import parse_quantile_list

    assert parse_quantile_list("0.1,0.5,0.9") == (0.1, 0.5, 0.9)
```

- [ ] **Step 2: Run failing parser test**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_neural_script.py::test_parse_quantile_list_accepts_comma_values -q
```

Expected: FAIL because `parse_quantile_list` is not defined.

- [ ] **Step 3: Add parser helper and CLI options**

Add this helper near `parse_args()`:

```python
def parse_quantile_list(value: str) -> tuple[float, ...]:
    quantiles = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if not quantiles:
        raise argparse.ArgumentTypeError("At least one quantile is required.")
    invalid = [quantile for quantile in quantiles if quantile <= 0.0 or quantile >= 1.0]
    if invalid:
        raise argparse.ArgumentTypeError(f"Quantiles must be within (0, 1): {invalid}")
    if 0.5 not in quantiles:
        raise argparse.ArgumentTypeError("Quantiles must include 0.5.")
    return tuple(sorted(set(quantiles)))
```

Change the `--loss-name` option:

```python
    parser.add_argument("--loss-name", choices=["mae", "directional_mae", "mqloss", "huber_mqloss"], default="mae")
```

Add these options:

```python
    parser.add_argument("--loss-delta", type=float, default=1.0)
    parser.add_argument("--quantiles", type=parse_quantile_list, default=())
    parser.add_argument("--quantile-weights", type=parse_quantile_list, default=())
    parser.add_argument("--quantile-deltas", type=parse_quantile_list, default=())
    parser.add_argument("--monotonicity-penalty", type=float, default=0.0)
```

When building `CarbonNeuralConfig`, pass:

```python
        loss_delta=args.loss_delta,
        quantiles=args.quantiles,
        quantile_weights=args.quantile_weights,
        quantile_deltas=args.quantile_deltas,
        monotonicity_penalty=args.monotonicity_penalty,
```

- [ ] **Step 4: Switch metrics for quantile predictions**

Import the metric helper:

```python
from pjm_forecast.eu_ets_path_quantile import quantile_metric_rows
from pjm_forecast.prediction_contract import is_quantile_prediction_frame
```

Replace:

```python
    metrics = metrics_by_horizon(predictions)
```

with:

```python
    if is_quantile_prediction_frame(predictions):
        metrics = quantile_metric_rows(predictions)
    else:
        metrics = metrics_by_horizon(predictions)
```

- [ ] **Step 5: Run script tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_neural_script.py -q
```

Expected: PASS.

---

### Task 3: Add Residual-Calibrated Persistence Interval

**Files:**
- Modify: `src/pjm_forecast/eu_ets_path_quantile.py`
- Test: `tests/test_eu_ets_path_quantile.py`

- [ ] **Step 1: Add failing baseline test**

Add this test to `tests/test_eu_ets_path_quantile.py`:

```python
def test_residual_calibrated_persistence_uses_calibration_residuals_by_horizon() -> None:
    from pjm_forecast.eu_ets_path_quantile import build_residual_calibrated_persistence_quantiles

    calibration = pd.DataFrame(
        [
            {"split": "validation", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "origin_y": 10.0, "y": 9.0},
            {"split": "validation", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "origin_y": 10.0, "y": 11.0},
            {"split": "validation", "origin_ds": "2024-01-01", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 2, "origin_y": 10.0, "y": 8.0},
            {"split": "validation", "origin_ds": "2024-01-02", "target_ds": "2024-01-04", "ds": "2024-01-04", "horizon": 2, "origin_y": 10.0, "y": 12.0},
        ]
    )
    forecast_grid = pd.DataFrame(
        [
            {"split": "test", "origin_ds": "2024-02-01", "target_ds": "2024-02-02", "ds": "2024-02-02", "horizon": 1, "origin_y": 20.0, "y": 22.0},
            {"split": "test", "origin_ds": "2024-02-01", "target_ds": "2024-02-03", "ds": "2024-02-03", "horizon": 2, "origin_y": 20.0, "y": 23.0},
        ]
    )

    baseline = build_residual_calibrated_persistence_quantiles(
        forecast_grid,
        calibration,
        quantiles=[0.1, 0.5, 0.9],
    )

    h1 = baseline[baseline["horizon"].eq(1)].sort_values("quantile")
    h2 = baseline[baseline["horizon"].eq(2)].sort_values("quantile")
    assert h1["y_pred"].tolist() == [19.2, 20.0, 20.8]
    assert h2["y_pred"].tolist() == [18.4, 20.0, 21.6]
```

- [ ] **Step 2: Run failing baseline test**

Run:

```powershell
python -m pytest tests/test_eu_ets_path_quantile.py::test_residual_calibrated_persistence_uses_calibration_residuals_by_horizon -q
```

Expected: FAIL because the function is not defined.

- [ ] **Step 3: Implement baseline**

Add this function to `src/pjm_forecast/eu_ets_path_quantile.py`:

```python
def build_residual_calibrated_persistence_quantiles(
    forecast_grid: pd.DataFrame,
    calibration_grid: pd.DataFrame,
    *,
    quantiles: Iterable[float],
    model_name: str = "residual_calibrated_persistence",
) -> pd.DataFrame:
    required = {"split", "horizon", "origin_ds", "target_ds", "ds", "origin_y", "y"}
    missing_forecast = required - set(forecast_grid.columns)
    missing_calibration = {"horizon", "origin_y", "y"} - set(calibration_grid.columns)
    if missing_forecast:
        raise ValueError(f"Forecast grid is missing required columns: {sorted(missing_forecast)}")
    if missing_calibration:
        raise ValueError(f"Calibration grid is missing required columns: {sorted(missing_calibration)}")

    quantile_values = _normalise_quantiles(quantiles)
    calibration = _normalise_prediction_grid(calibration_grid).dropna(subset=["horizon", "origin_y", "y"]).copy()
    calibration["residual"] = calibration["y"].astype(float) - calibration["origin_y"].astype(float)
    forecast = _normalise_prediction_grid(forecast_grid).dropna(subset=["horizon", "origin_y", "y"]).copy()

    rows: list[dict[str, object]] = []
    for horizon, horizon_forecast in forecast.groupby("horizon", sort=True):
        horizon_calibration = calibration.loc[calibration["horizon"].astype(int).eq(int(horizon))]
        if horizon_calibration.empty:
            continue
        residuals = horizon_calibration["residual"].to_numpy(dtype=float)
        residual_quantiles = {quantile: float(np.quantile(residuals, quantile)) for quantile in quantile_values}
        for row in horizon_forecast.drop_duplicates(subset=GRID_COLUMNS).itertuples(index=False):
            for quantile in quantile_values:
                rows.append(
                    {
                        "origin_ds": row.origin_ds,
                        "target_ds": row.target_ds,
                        "ds": row.ds,
                        "horizon": int(row.horizon),
                        "origin_y": float(row.origin_y),
                        "y": float(row.y),
                        "quantile": float(quantile),
                        "y_pred": float(row.origin_y) + residual_quantiles[quantile],
                        "model": model_name,
                        "model_family": "naive",
                        "feature_set": "residual_calibrated_persistence",
                        "target_mode": "persistence_residual",
                        "split": row.split,
                        "seed": -1,
                        "train_rows": int(len(horizon_calibration)),
                    }
                )
    if not rows:
        return _empty_quantile_prediction_frame()
    return pd.DataFrame(rows).sort_values(["split", "origin_ds", "horizon", "quantile"]).reset_index(drop=True)
```

- [ ] **Step 4: Run path quantile tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_path_quantile.py -q
```

Expected: PASS.

---

### Task 4: Add Quality-Zone Scoring

**Files:**
- Create: `src/pjm_forecast/eu_ets_quality_zone.py`
- Create: `tests/test_eu_ets_quality_zone.py`

- [ ] **Step 1: Write failing quality-zone tests**

Create `tests/test_eu_ets_quality_zone.py`:

```python
from __future__ import annotations

import pandas as pd


def test_quality_zone_marks_candidate_when_validation_beats_baseline() -> None:
    from pjm_forecast.eu_ets_quality_zone import quality_zone_rows

    metrics = pd.DataFrame(
        [
            {"split": "validation", "model": "rolling_empirical", "model_family": "naive", "feature_set": "rolling_empirical", "horizon": "h20", "mean_pinball_loss": 1.00, "winkler_score_0.10_0.90": 5.00, "coverage_0.10_0.90": 0.80, "quantile_crossing_rate": 0.0},
            {"split": "validation", "model": "nhits_h20", "model_family": "nhits", "feature_set": "auction_ohlcv", "horizon": "h20", "mean_pinball_loss": 0.98, "winkler_score_0.10_0.90": 4.80, "coverage_0.10_0.90": 0.81, "quantile_crossing_rate": 0.0},
        ]
    )

    zones = quality_zone_rows(metrics, baseline_model="rolling_empirical")
    row = zones[zones["model"].eq("nhits_h20")].iloc[0]

    assert row["pinball_skill_vs_baseline"] == 0.020000000000000018
    assert row["winkler_skill_vs_baseline"] == 0.040000000000000036
    assert bool(row["is_quality_zone"])


def test_add_regime_labels_uses_origin_time_columns() -> None:
    from pjm_forecast.eu_ets_quality_zone import add_regime_labels

    predictions = pd.DataFrame(
        {
            "origin_ds": pd.date_range("2024-01-01", periods=3, freq="D"),
            "y_pred": [10.0, 11.0, 12.0],
        }
    )
    origin_features = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=3, freq="D"),
            "origin_volatility_20": [0.1, 0.5, 1.0],
            "origin_trend_20": [-2.0, 0.0, 2.0],
        }
    )

    labelled = add_regime_labels(predictions, origin_features)

    assert labelled["volatility_regime"].tolist() == ["low_vol", "mid_vol", "high_vol"]
    assert labelled["trend_regime"].tolist() == ["down_trend", "flat_trend", "up_trend"]
```

- [ ] **Step 2: Run failing quality-zone tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_quality_zone.py -q
```

Expected: FAIL because the module is not defined.

- [ ] **Step 3: Implement quality-zone module**

Create `src/pjm_forecast/eu_ets_quality_zone.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd


def quality_zone_rows(
    metrics: pd.DataFrame,
    *,
    baseline_model: str,
    pinball_tolerance: float = 0.01,
    min_coverage: float = 0.75,
    max_coverage: float = 0.85,
    max_crossing_rate: float = 0.02,
) -> pd.DataFrame:
    required = {"split", "model", "horizon", "mean_pinball_loss", "winkler_score_0.10_0.90", "coverage_0.10_0.90", "quantile_crossing_rate"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Metrics are missing required columns: {sorted(missing)}")

    frame = metrics.copy()
    baseline = frame.loc[frame["model"].eq(baseline_model), ["split", "horizon", "mean_pinball_loss", "winkler_score_0.10_0.90"]].rename(
        columns={
            "mean_pinball_loss": "baseline_pinball_loss",
            "winkler_score_0.10_0.90": "baseline_winkler_score_0.10_0.90",
        }
    )
    joined = frame.merge(baseline, on=["split", "horizon"], how="left")
    joined["pinball_skill_vs_baseline"] = 1.0 - joined["mean_pinball_loss"] / joined["baseline_pinball_loss"]
    joined["winkler_skill_vs_baseline"] = 1.0 - joined["winkler_score_0.10_0.90"] / joined["baseline_winkler_score_0.10_0.90"]
    joined["is_quality_zone"] = (
        joined["split"].eq("validation")
        & joined["model"].ne(baseline_model)
        & joined["pinball_skill_vs_baseline"].ge(-pinball_tolerance)
        & joined["winkler_skill_vs_baseline"].gt(0.0)
        & joined["coverage_0.10_0.90"].between(min_coverage, max_coverage)
        & joined["quantile_crossing_rate"].le(max_crossing_rate)
    )
    return joined.reset_index(drop=True)


def add_regime_labels(predictions: pd.DataFrame, origin_features: pd.DataFrame) -> pd.DataFrame:
    required_predictions = {"origin_ds"}
    required_features = {"ds", "origin_volatility_20", "origin_trend_20"}
    missing_predictions = required_predictions - set(predictions.columns)
    missing_features = required_features - set(origin_features.columns)
    if missing_predictions:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing_predictions)}")
    if missing_features:
        raise ValueError(f"Origin features are missing required columns: {sorted(missing_features)}")

    left = predictions.copy()
    left["origin_ds"] = pd.to_datetime(left["origin_ds"], utc=False)
    right = origin_features.loc[:, ["ds", "origin_volatility_20", "origin_trend_20"]].copy()
    right["ds"] = pd.to_datetime(right["ds"], utc=False)
    merged = left.merge(right, left_on="origin_ds", right_on="ds", how="left").drop(columns=["ds"])

    vol = merged["origin_volatility_20"].astype(float)
    trend = merged["origin_trend_20"].astype(float)
    low, high = vol.quantile([1.0 / 3.0, 2.0 / 3.0])
    merged["volatility_regime"] = np.select(
        [vol <= low, vol >= high],
        ["low_vol", "high_vol"],
        default="mid_vol",
    )
    merged["trend_regime"] = np.select(
        [trend < 0.0, trend > 0.0],
        ["down_trend", "up_trend"],
        default="flat_trend",
    )
    return merged
```

- [ ] **Step 4: Run quality-zone tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_quality_zone.py -q
```

Expected: PASS.

---

### Task 5: Add Scenario Path Generator and Multivariate Scores

**Files:**
- Create: `src/pjm_forecast/eu_ets_scenario_paths.py`
- Create: `tests/test_eu_ets_scenario_paths.py`

- [ ] **Step 1: Write failing scenario tests**

Create `tests/test_eu_ets_scenario_paths.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd


def test_sample_residual_copula_paths_preserves_origin_and_horizon_shape() -> None:
    from pjm_forecast.eu_ets_scenario_paths import sample_residual_copula_paths

    quantiles = pd.DataFrame(
        [
            {"origin_ds": "2024-02-01", "horizon": 1, "quantile": 0.1, "y_pred": 9.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 1, "quantile": 0.5, "y_pred": 10.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 1, "quantile": 0.9, "y_pred": 11.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "quantile": 0.1, "y_pred": 8.0, "y": 12.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "quantile": 0.5, "y_pred": 10.0, "y": 12.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "quantile": 0.9, "y_pred": 12.0, "y": 12.0},
        ]
    )
    residual_paths = np.array([[-1.0, -2.0], [1.0, 2.0]], dtype=float)

    scenarios = sample_residual_copula_paths(
        quantiles,
        residual_paths=residual_paths,
        n_paths=2,
        random_seed=1,
    )

    assert len(scenarios) == 4
    assert sorted(scenarios["scenario_id"].unique().tolist()) == [0, 1]
    assert scenarios.groupby("scenario_id")["horizon"].apply(list).tolist() == [[1, 2], [1, 2]]


def test_scenario_metric_rows_reports_energy_and_nearest_distance() -> None:
    from pjm_forecast.eu_ets_scenario_paths import scenario_metric_rows

    scenarios = pd.DataFrame(
        [
            {"origin_ds": "2024-02-01", "horizon": 1, "scenario_id": 0, "y_scenario": 10.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "scenario_id": 0, "y_scenario": 12.0, "y": 12.0},
            {"origin_ds": "2024-02-01", "horizon": 1, "scenario_id": 1, "y_scenario": 13.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "scenario_id": 1, "y_scenario": 14.0, "y": 12.0},
        ]
    )

    metrics = scenario_metric_rows(scenarios)
    row = metrics.iloc[0]

    assert row["scenario_paths"] == 2
    assert row["origins"] == 1
    assert row["nearest_scenario_l2"] == 1.0
    assert row["energy_score"] > 0.0
```

- [ ] **Step 2: Run failing scenario tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_scenario_paths.py -q
```

Expected: FAIL because the module is not defined.

- [ ] **Step 3: Implement scenario module**

Create `src/pjm_forecast/eu_ets_scenario_paths.py` with deterministic sampling, one row per `origin_ds x scenario_id x horizon`, and metrics grouped by model metadata when present. Use only residual paths computed from training or validation residuals supplied by the caller.

Core function signatures:

```python
def sample_residual_copula_paths(
    quantile_predictions: pd.DataFrame,
    *,
    residual_paths: np.ndarray,
    n_paths: int,
    random_seed: int,
) -> pd.DataFrame:
    ...


def scenario_metric_rows(scenarios: pd.DataFrame) -> pd.DataFrame:
    ...
```

`sample_residual_copula_paths()` must:

- Pivot quantiles to q10/q50/q90 by `origin_ds, horizon`.
- Draw residual vectors with replacement from `residual_paths`.
- Scale residual vectors by `(q90 - q10) / empirical_iqr`.
- Use q50 as the center path.
- Return `origin_ds`, `horizon`, `scenario_id`, `y_scenario`, `y`, plus metadata columns copied from quantile predictions.

`scenario_metric_rows()` must:

- Build one true vector per origin.
- Build one scenario matrix per origin.
- Compute nearest scenario L2 distance.
- Compute Energy Score as `mean(||S_i - y||) - 0.5 * mean(||S_i - S_j||)`.
- Compute a first-order Variogram Score over horizon pairs.

- [ ] **Step 4: Run scenario tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_scenario_paths.py -q
```

Expected: PASS.

---

### Task 6: Add Grid Runner and Quality-Zone Analysis Script

**Files:**
- Create: `scripts/experiments/run_eu_ets_neural_quantile_grid.py`
- Create: `scripts/experiments/analyze_eu_ets_quality_zones.py`
- Test: `tests/test_eu_ets_neural_quantile_grid_script.py`
- Test: `tests/test_eu_ets_quality_zone_script.py`

- [ ] **Step 1: Add grid builder test**

Create `tests/test_eu_ets_neural_quantile_grid_script.py`:

```python
from __future__ import annotations


def test_build_neural_quantile_grid_has_expected_screen_size() -> None:
    from scripts.experiments.run_eu_ets_neural_quantile_grid import build_neural_quantile_grid

    grid = build_neural_quantile_grid(
        horizons=[5, 10],
        models=["nhits", "nbeatsx"],
        feature_sets=["auction", "auction_ohlcv"],
        input_sizes=[7, 14],
        losses=["mqloss"],
        seeds=[7],
    )

    assert len(grid) == 16
    assert grid[0]["quantiles"] == "0.1,0.5,0.9"
    assert grid[0]["split"] == "validation"
```

- [ ] **Step 2: Implement grid builder and dry-run manifest**

Create `scripts/experiments/run_eu_ets_neural_quantile_grid.py` with:

```python
def build_neural_quantile_grid(
    *,
    horizons: list[int],
    models: list[str],
    feature_sets: list[str],
    input_sizes: list[int],
    losses: list[str],
    seeds: list[int],
) -> list[dict[str, object]]:
    rows = []
    for split in ["validation", "test"]:
        for horizon in horizons:
            for model in models:
                for feature_set in feature_sets:
                    for input_size in input_sizes:
                        for loss_name in losses:
                            for seed in seeds:
                                rows.append(
                                    {
                                        "split": split,
                                        "horizon": int(horizon),
                                        "model": model,
                                        "feature_set": feature_set,
                                        "input_size": int(input_size),
                                        "loss_name": loss_name,
                                        "seed": int(seed),
                                        "quantiles": "0.1,0.5,0.9",
                                    }
                                )
    return rows
```

The script should write `run_manifest.csv` before launching commands. Use `--dry-run` as the default mode; require `--execute` to run training.

- [ ] **Step 3: Add analysis script test**

Create `tests/test_eu_ets_quality_zone_script.py`:

```python
from __future__ import annotations

import pandas as pd


def test_load_metric_files_concatenates_csvs(tmp_path) -> None:
    from scripts.experiments.analyze_eu_ets_quality_zones import load_metric_files

    first = tmp_path / "a_metrics.csv"
    second = tmp_path / "b_metrics.csv"
    pd.DataFrame([{"model": "a", "split": "validation"}]).to_csv(first, index=False)
    pd.DataFrame([{"model": "b", "split": "test"}]).to_csv(second, index=False)

    loaded = load_metric_files([first, second])

    assert loaded["model"].tolist() == ["a", "b"]
```

- [ ] **Step 4: Implement analysis script**

Create `scripts/experiments/analyze_eu_ets_quality_zones.py` with:

```python
def load_metric_files(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    if not frames:
        raise ValueError("At least one metric file is required.")
    return pd.concat(frames, ignore_index=True, sort=False)
```

The CLI should:

- Accept `--metrics-glob`.
- Accept `--baseline-model rolling_empirical`.
- Write `quality_zones.csv`.
- Write `quality_zones.md` with validation candidates and test confirmation rows.

- [ ] **Step 5: Run script tests**

Run:

```powershell
python -m pytest tests/test_eu_ets_neural_quantile_grid_script.py tests/test_eu_ets_quality_zone_script.py -q
```

Expected: PASS.

---

### Task 7: Run Validation Screen, Confirm Quality Zones, and Freeze Claims

**Files:**
- Write artifacts only under `artifacts_experiments/eu_ets_neural_quantile_quality_zone_2026_07_06/`
- Do not add data or artifacts to git.

- [ ] **Step 1: Run unit tests before long jobs**

Run:

```powershell
python -m pytest tests/test_eu_ets_secondary_neural_script.py tests/test_eu_ets_secondary_nhits.py tests/test_eu_ets_path_quantile.py tests/test_eu_ets_quality_zone.py tests/test_eu_ets_scenario_paths.py -q
```

Expected: PASS.

- [ ] **Step 2: Generate dry-run manifest**

Run:

```powershell
python scripts\experiments\run_eu_ets_neural_quantile_grid.py --dry-run --output-dir artifacts_experiments\eu_ets_neural_quantile_quality_zone_2026_07_06
```

Expected: `run_manifest.csv` exists and includes validation and test rows for the pre-declared grid.

- [ ] **Step 3: Execute validation screen only**

Run:

```powershell
python scripts\experiments\run_eu_ets_neural_quantile_grid.py --execute --split validation --output-dir artifacts_experiments\eu_ets_neural_quantile_quality_zone_2026_07_06
```

Expected: validation prediction and metric CSVs exist for each completed run.

- [ ] **Step 4: Analyze validation candidates**

Run:

```powershell
python scripts\experiments\analyze_eu_ets_quality_zones.py --metrics-glob "artifacts_experiments\eu_ets_neural_quantile_quality_zone_2026_07_06\**\*_metrics.csv" --baseline-model rolling_empirical --output-dir artifacts_experiments\eu_ets_neural_quantile_quality_zone_2026_07_06\analysis_summary
```

Expected: `quality_zones.csv` and `quality_zones.md` identify validation candidates only.

- [ ] **Step 5: Run seed confirmation for validation candidates**

Run the grid runner with `--candidate-manifest` generated by the analysis script and seeds `7,13,29`.

Expected: each candidate has three validation seeds and no quality-zone decision uses test metrics.

- [ ] **Step 6: Run locked test confirmation**

Run test only for seed-confirmed validation candidates.

Expected: test tables are labelled `confirmation`, not `selection`.

- [ ] **Step 7: Write final summary**

Create `artifacts_experiments\eu_ets_neural_quantile_quality_zone_2026_07_06\analysis_summary\summary.md` with these sections:

- Data and proxy caveat.
- Pre-declared grid.
- Validation-selected quality zones.
- Test confirmation.
- Where neural quantile helps.
- Where rolling empirical remains stronger.
- Scenario-path metrics.
- Claims allowed.
- Claims not allowed.

---

## Execution Notes

- Keep all generated data and artifacts out of git.
- Do not run `git reset`.
- If commits are requested, stage only the files changed by the completed task.
- Use `git status --short --branch` before and after each implementation task.
- Use validation for selection and test for confirmation only.
- Say `trading days` in summaries and tables.
- Keep `auction_ohlcv_power_top30` on shared-grid comparisons only.

## Self-Review

- Spec coverage: The plan covers neural quantile loss, q10/q50/q90 output, H5/H10/H20, auction/OHLCV/power feature sets, residual-calibrated persistence, rolling empirical, LightGBM-compatible quantile metrics, scenario paths, and quality-zone discovery.
- Placeholder scan: No step depends on an undefined decision; each new function has a concrete signature and test.
- Type consistency: All prediction rows use `origin_ds`, `target_ds`, `ds`, `horizon`, `origin_y`, `y`, `quantile`, `y_pred`, `model`, `split`, and `seed`, matching the existing quantile metric contract.
