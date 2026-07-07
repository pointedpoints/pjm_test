from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


def test_statistical_script_can_be_executed_by_path() -> None:
    script_path = Path("scripts/experiments/run_eu_ets_statistical_baselines.py")

    result = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "statistical baselines" in result.stdout


def test_lasso_direct_delta_predictions_match_tree_schema() -> None:
    from scripts.experiments import run_eu_ets_statistical_baselines as script

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=6, freq="D"),
            "split": ["train", "train", "train", "train", "validation", "holdout"],
            "y": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "y_h1": [11.0, 12.0, 13.0, 14.0, 15.0, float("nan")],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )

    predictions = script.evaluate_one(
        frame,
        split="validation",
        model_family="lasso",
        feature_set="unit",
        features=["feat"],
        train_window_rows=4,
        min_train_rows=3,
        target_mode="direct_delta",
        horizons=(1,),
        lasso_alpha=0.001,
    )

    assert list(predictions["model_family"].unique()) == ["lasso"]
    assert list(predictions["target_mode"].unique()) == ["direct_delta"]
    assert predictions["horizon"].tolist() == [1]
    assert predictions["origin_y"].tolist() == [14.0]
    assert abs(float(predictions["y_pred"].iloc[0]) - 15.0) < 1e-6
    assert {"origin_ds", "target_ds", "ds", "y", "y_pred", "raw_prediction"} <= set(predictions.columns)


def test_arimax_restores_direct_delta_prediction(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_statistical_baselines as script

    monkeypatch.setattr(script, "fit_predict_arimax", lambda **_kwargs: 2.5)
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=5, freq="D"),
            "split": ["train", "train", "train", "validation", "holdout"],
            "y": [10.0, 11.0, 12.0, 13.0, 14.0],
            "y_h1": [11.0, 12.0, 13.0, 14.0, float("nan")],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    predictions = script.evaluate_one(
        frame,
        split="validation",
        model_family="arimax",
        feature_set="unit",
        features=["feat"],
        train_window_rows=3,
        min_train_rows=2,
        target_mode="direct_delta",
        horizons=(1,),
        arima_order=(1, 0, 0),
    )

    row = predictions.iloc[0]
    assert row["model_family"] == "arimax"
    assert row["prediction_space"] == "direct_delta"
    assert row["raw_prediction"] == 2.5
    assert row["y_pred"] == 15.5


def test_statistical_evaluate_one_excludes_multi_horizon_targets_after_origin(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_statistical_baselines as script

    def fake_arimax(**kwargs):
        target = script.target_values(kwargs["train_ready"], kwargs["target_column"], kwargs["target_mode"])
        return float(target.mean())

    monkeypatch.setattr(script, "fit_predict_arimax", fake_arimax)
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=7, freq="D"),
            "split": ["train", "train", "train", "train", "validation", "holdout", "holdout"],
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0],
            "y_h2": [13.0, 16.0, 20.0, 25.0, 31.0, float("nan"), float("nan")],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )

    predictions = script.evaluate_one(
        frame,
        split="validation",
        model_family="arimax",
        feature_set="unit",
        features=["feat"],
        train_window_rows=4,
        min_train_rows=2,
        target_mode="direct_delta",
        horizons=(2,),
        arima_order=(1, 0, 0),
    )

    assert predictions["origin_ds"].tolist() == [pd.Timestamp("2024-01-05")]
    assert predictions["y_pred"].tolist() == [25.0]
    assert predictions["train_rows"].tolist() == [3]


def test_garch_outputs_variance_forecast(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_statistical_baselines as script

    monkeypatch.setattr(script, "fit_predict_garch", lambda **_kwargs: (0.10, 0.04))
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=5, freq="D"),
            "split": ["train", "train", "train", "validation", "holdout"],
            "y": [10.0, 11.0, 12.0, 13.0, 14.3],
            "y_h1": [11.0, 12.0, 13.0, 14.3, float("nan")],
        }
    )

    predictions = script.evaluate_one(
        frame,
        split="validation",
        model_family="garch",
        feature_set="returns_only",
        features=[],
        train_window_rows=3,
        min_train_rows=2,
        target_mode="log_return",
        horizons=(1,),
    )

    row = predictions.iloc[0]
    assert row["model_family"] == "garch"
    assert row["raw_prediction"] == 0.10
    assert row["variance_forecast"] == 0.04
    assert abs(row["y_pred"] - 13.0 * __import__("math").exp(0.10)) < 1e-9


def test_manifest_records_statistical_run_matrix_and_selection_json(tmp_path) -> None:
    from scripts.experiments import run_eu_ets_statistical_baselines as script

    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps({"selected_features": ["power_da_de_lu_mean_lag1"]}), encoding="utf-8")
    args = argparse.Namespace(
        supervised_input="supervised.csv",
        power_input="power.csv",
        output_dir=tmp_path,
        train_window_rows=400,
        min_train_rows=100,
        models=["lasso", "arimax", "garch"],
        feature_sets=["combined_top30"],
        target_modes=["direct_delta", "log_return"],
        splits=["validation"],
        horizons=[1],
        selection_jsons=[f"combined_top30={selection_path}"],
        lasso_alpha=0.01,
        arima_order=[1, 0, 0],
        garch_p=1,
        garch_q=1,
    )

    manifest = script.build_manifest(
        args,
        rows=10,
        date_min="2024-01-01",
        date_max="2024-01-10",
        selected_features_by_set={"combined_top30": ["power_da_de_lu_mean_lag1"]},
    )

    assert manifest["statistical_config"]["lasso_alpha"] == 0.01
    assert manifest["statistical_config"]["arima_order"] == [1, 0, 0]
    assert manifest["statistical_config"]["garch"] == {"p": 1, "q": 1}
    assert manifest["selection_jsons"]["combined_top30"].endswith("selection.json")
    assert len(manifest["runs"]) == 6
