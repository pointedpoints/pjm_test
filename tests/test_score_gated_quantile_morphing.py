from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "experiments" / "run_score_gated_quantile_morphing.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_score_gated_quantile_morphing", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _prediction_frame(*, start: str = "2026-01-01", days: int = 4, model: str = "winsor") -> pd.DataFrame:
    rows = []
    for ts in pd.date_range(start, periods=days * 24, freq="h"):
        actual = 30.0 + float(ts.hour)
        if ts.day % 3 == 0 and ts.hour in {17, 18, 19}:
            actual += 120.0
        center = actual - (30.0 if model == "winsor" and actual > 100.0 else 5.0)
        if model == "raw":
            center = actual - (10.0 if actual > 100.0 else 6.0)
        for quantile, offset in [(0.1, -8.0), (0.5, 0.0), (0.9, 8.0), (0.99, 16.0)]:
            rows.append(
                {
                    "ds": ts,
                    "quantile": quantile,
                    "y": min(actual, 80.0) if model == "winsor" else actual,
                    "y_pred": center + offset,
                    "model": model,
                    "split": "validation",
                    "seed": 7,
                    "metadata": "{}",
                }
            )
    return pd.DataFrame(rows)


def _feature_store(*, start: str = "2026-01-01", days: int = 4) -> pd.DataFrame:
    rows = []
    for ts in pd.date_range(start, periods=days * 24, freq="h"):
        actual = 30.0 + float(ts.hour)
        is_spike_hour = ts.day % 3 == 0 and ts.hour in {17, 18, 19}
        if is_spike_hour:
            actual += 120.0
        rows.append(
            {
                "ds": ts,
                "y": actual,
                "spike_occurrence_score": 0.9 if is_spike_hour else 0.25 + 0.01 * ts.hour,
                "spike_magnitude_score": 0.8 if is_spike_hour else 0.1,
            }
        )
    return pd.DataFrame(rows)


def test_validate_aligned_predictions_rejects_missing_quantile_key() -> None:
    module = _load_script_module()
    winsor = _prediction_frame(model="winsor")
    raw = _prediction_frame(model="raw").iloc[:-1].copy()

    with pytest.raises(ValueError, match="key set mismatch"):
        module.validate_aligned_predictions(winsor, raw, label="validation")


def test_replace_with_raw_truth_overwrites_winsor_targets() -> None:
    module = _load_script_module()
    winsor = _prediction_frame(model="winsor")
    feature = _feature_store()

    replaced = module.replace_with_raw_context(winsor, feature, label="winsor validation")

    point = replaced.loc[replaced["quantile"].eq(0.5), ["ds", "y"]].merge(feature[["ds", "y"]], on="ds")
    assert np.allclose(point["y_x"], point["y_y"])
    assert set(["spike_occurrence_score", "spike_magnitude_score"]) <= set(replaced.columns)


def test_split_validation_by_day_keeps_whole_days() -> None:
    module = _load_script_module()
    frame = _prediction_frame(days=5)

    calib, select = module.split_validation_calib_select(frame)

    calib_days = set(pd.to_datetime(calib["ds"]).dt.normalize())
    select_days = set(pd.to_datetime(select["ds"]).dt.normalize())
    assert calib_days.isdisjoint(select_days)
    assert len(calib_days) == 2
    assert len(select_days) == 3
    assert len(calib) == 2 * 24 * 4
    assert len(select) == 3 * 24 * 4


def test_hard_switch_uses_risk_threshold_not_gate_threshold() -> None:
    module = _load_script_module()
    risk = pd.Series([0.1, 0.8], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))

    weights = module.compute_base_gate(
        risk,
        threshold=0.5,
        k=2.0,
        hard_switch=True,
    )

    assert weights.tolist() == [0.0, 1.0]


def test_morph_predictions_clips_weights_and_repairs_monotonicity() -> None:
    module = _load_script_module()
    winsor = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-01")] * 4,
            "quantile": [0.1, 0.5, 0.9, 0.99],
            "y_pred": [10.0, 20.0, 30.0, 40.0],
            "y": [20.0] * 4,
            "model": ["winsor"] * 4,
            "split": ["validation"] * 4,
            "seed": [7] * 4,
            "metadata": ["{}"] * 4,
            "spike_occurrence_score": [0.9] * 4,
            "spike_magnitude_score": [0.9] * 4,
        }
    )
    raw = winsor.copy()
    raw["y_pred"] = [10.0, 20.0, 100.0, 41.0]

    morphed, diagnostics = module.morph_predictions(
        winsor,
        raw,
        base_weight=pd.Series([1.0], index=pd.DatetimeIndex([pd.Timestamp("2026-01-01")])),
        q_scale={0.1: 0.0, 0.5: 0.0, 0.9: 1.2, 0.99: 0.0},
        method_name="test_method",
        split_name="validation_select",
    )

    grid = morphed.pivot(index="ds", columns="quantile", values="y_pred")
    assert grid.loc[pd.Timestamp("2026-01-01"), 0.99] >= grid.loc[pd.Timestamp("2026-01-01"), 0.9]
    assert diagnostics["clip_count"] == 1
    assert diagnostics["crossing_before_count"] > 0
    assert diagnostics["crossing_after_count"] == 0
    assert diagnostics["repair_count"] > 0


def test_objective_penalizes_normal_regression_and_q99_underprediction() -> None:
    module = _load_script_module()
    candidate = _prediction_frame(model="winsor")
    baseline = _prediction_frame(model="winsor")
    feature = _feature_store()
    candidate = module.replace_with_raw_context(candidate, feature, label="candidate")
    baseline = module.replace_with_raw_context(baseline, feature, label="baseline")
    candidate.loc[candidate["quantile"].eq(0.5), "y_pred"] -= 5.0
    candidate.loc[candidate["quantile"].eq(0.99), "y_pred"] -= 20.0

    candidate_metrics = module.compute_scorecard_metrics(candidate, risk_frame=feature)
    baseline_metrics = module.compute_scorecard_metrics(baseline, risk_frame=feature)
    objective = module.compute_selection_objective(candidate_metrics, baseline_metrics)

    assert objective["q99_underprediction_mean"] > baseline_metrics["q99_underprediction_mean"]
    assert objective["normal_q50_regression_penalty"] > 0.0
    assert objective["objective"] > candidate_metrics["spike_day_q50_mae"]


def test_candidate_grid_adds_uniform_hourly_and_max_daily_hourly_ablations() -> None:
    module = _load_script_module()
    thresholds = {
        "day": [{"quantile": 0.7, "value": 1.1}],
        "hour": [{"quantile": 0.8, "value": 0.9}],
    }

    candidates = module.candidate_grid(thresholds)

    uniform_hourly = [
        candidate
        for candidate in candidates
        if candidate.method == "uniform_morph_hourly"
        and candidate.gate_type == "hourly"
        and candidate.hour_threshold_quantile == 0.8
        and candidate.q_scale_template == "uniform"
    ]
    uniform_max = [
        candidate
        for candidate in candidates
        if candidate.method == "uniform_morph_max_daily_hourly"
        and candidate.gate_type == "max_daily_hourly"
        and candidate.day_threshold_quantile == 0.7
        and candidate.hour_threshold_quantile == 0.8
        and candidate.q_scale_template == "uniform"
    ]
    assert len(uniform_hourly) == len(module.K_GRID)
    assert len(uniform_max) == len(module.K_GRID)


def test_max_daily_hourly_hard_switch_uses_binary_gates() -> None:
    """Bug #3: max_daily_hourly base_weight_for_frame must pass
    hard_switch=params.hard_switch to compute_base_gate so that the
    gates are binary (0/1) not sigmoid."""
    module = _load_script_module()
    frame = _prediction_frame(model="winsor")
    feature = _feature_store()
    frame = module.replace_with_raw_context(frame, feature, label="test")

    params = module.CandidateParams(
        method="hard_switch_max_daily_hourly",
        gate_type="max_daily_hourly",
        day_threshold_value=0.5,
        hour_threshold_value=0.5,
        k=2.0,
        hard_switch=True,
    )

    weight = module.base_weight_for_frame(frame, params)
    values = weight.to_numpy(dtype=float)

    # With hard_switch=True, weights must be binary 0/1, not sigmoid continuous
    unique = np.unique(values)
    assert len(unique) <= 2, f"hard_switch max_daily_hourly produced {len(unique)} unique values, expected 0/1 only: {unique}"
    for v in unique:
        assert np.isclose(v, 0.0) or np.isclose(v, 1.0), f"non-binary value {v} in hard_switch max_daily_hourly"


def test_max_daily_hourly_non_hard_switch_uses_sigmoid_values() -> None:
    """Without hard_switch, max_daily_hourly should produce
    continuous sigmoid values (not binary)."""
    module = _load_script_module()
    frame = _prediction_frame(model="winsor")
    feature = _feature_store()
    frame = module.replace_with_raw_context(frame, feature, label="test")

    params = module.CandidateParams(
        method="uniform_morph_max_daily_hourly",
        gate_type="max_daily_hourly",
        day_threshold_value=0.5,
        hour_threshold_value=0.5,
        k=2.0,
        hard_switch=False,
    )

    weight = module.base_weight_for_frame(frame, params)
    values = weight.to_numpy(dtype=float)

    # With sigmoid, should have intermediate values
    mid_values = values[(values > 0.01) & (values < 0.99)]
    assert len(mid_values) > 0, "sigmoid max_daily_hourly should produce intermediate values"


def test_repair_impact_rows_compare_selected_method_before_and_after_repair() -> None:
    module = _load_script_module()
    timestamps = [pd.Timestamp("2026-01-01 18:00:00")] * 4 + [pd.Timestamp("2026-01-02 18:00:00")] * 4
    winsor = pd.DataFrame(
        {
            "ds": timestamps,
            "quantile": [0.1, 0.5, 0.9, 0.99] * 2,
            "y_pred": [80.0, 90.0, 100.0, 110.0, 35.0, 45.0, 55.0, 65.0],
            "y": [140.0] * 4 + [50.0] * 4,
            "model": ["winsor"] * 8,
            "split": ["validation"] * 8,
            "seed": [7] * 8,
            "metadata": ["{}"] * 8,
            "spike_occurrence_score": [0.9] * 4 + [0.2] * 4,
            "spike_magnitude_score": [0.9] * 4 + [0.1] * 4,
        }
    )
    raw = winsor.copy()
    raw["y_pred"] = [80.0, 90.0, 150.0, 111.0, 35.0, 45.0, 55.0, 65.0]
    params = module.CandidateParams(
        method="uniform_morph_daily",
        gate_type="daily",
        day_threshold_value=0.0,
        k=2.0,
        q_scale_template="uniform",
        hard_switch=True,
    )

    rows = module.repair_impact_rows(winsor, raw, params, split_name="validation_select")

    impact = pd.DataFrame(rows).set_index("repair_stage")
    assert set(impact.index) == {"before_repair", "after_repair"}
    assert impact.loc["after_repair", "q99_underprediction_max"] < impact.loc["before_repair", "q99_underprediction_max"]
    assert impact.loc["before_repair", "crossing_before_count"] > 0
    assert impact.loc["after_repair", "crossing_after_count"] == 0


def test_write_strict_json_rejects_nan_values(tmp_path: Path) -> None:
    module = _load_script_module()
    path = tmp_path / "params.json"

    module.write_strict_json(path, {"x": float("nan"), "nested": {"y": float("inf")}})

    loaded = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert loaded == {"x": None, "nested": {"y": None}}


def test_cli_missing_file_message_is_clear(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--winsor-validation",
            str(tmp_path / "missing_winsor_validation.parquet"),
            "--winsor-test",
            str(tmp_path / "missing_winsor_test.parquet"),
            "--raw-validation",
            str(tmp_path / "missing_raw_validation.parquet"),
            "--raw-test",
            str(tmp_path / "missing_raw_test.parquet"),
            "--feature-store",
            str(tmp_path / "missing_feature_store.parquet"),
        ],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 1
    assert "score_gated_quantile_morphing failed:" in result.stderr
    assert "Missing winsor validation prediction:" in result.stderr
