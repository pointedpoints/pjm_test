from __future__ import annotations

import argparse

import pandas as pd


def test_path_quantile_script_manifest_records_protocol() -> None:
    from scripts.experiments import run_eu_ets_path_quantile_baselines as script

    args = argparse.Namespace(
        supervised_input="supervised.csv",
        power_input="power.csv",
        output_dir="out",
        train_window_rows=400,
        min_train_rows=100,
        seeds=[7],
        models=["lightgbm"],
        feature_sets=["auction"],
        target_modes=["direct_delta"],
        quantiles=[0.1, 0.5, 0.9],
        horizons=[1, 2, 3, 4, 5],
        splits=["validation"],
        max_origins=2,
        selection_jsons=[],
    )

    manifest = script.build_manifest(
        args,
        rows=123,
        date_min="2019-01-01",
        date_max="2026-06-01",
        selected_features_by_set={},
    )

    assert manifest["protocol"]["task"] == "5-day probabilistic path forecasting"
    assert manifest["quantiles"] == [0.1, 0.5, 0.9]
    assert manifest["horizons"] == [1, 2, 3, 4, 5]
    assert manifest["runs"] == [
        {
            "split": "validation",
            "seed": 7,
            "model_family": "lightgbm",
            "feature_set": "auction",
            "target_mode": "direct_delta",
            "train_window_rows": 400,
        }
    ]


def test_evaluate_one_outputs_quantile_rows_and_restores_direct_delta(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_path_quantile_baselines as script

    class MeanEstimator:
        def fit(self, _x, y):
            self.value = float(y.mean())
            return self

        def predict(self, _x):
            return [self.value]

    monkeypatch.setattr(script, "quantile_estimator", lambda *_args, **_kwargs: MeanEstimator())
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=5, freq="D"),
            "split": ["train", "train", "train", "validation", "holdout"],
            "y": [10.0, 11.0, 13.0, 16.0, 20.0],
            "y_h1": [11.0, 13.0, 16.0, 20.0, float("nan")],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    predictions = script.evaluate_one(
        frame,
        split="validation",
        model_family="lightgbm",
        feature_set="unit",
        features=["feat"],
        seed=7,
        train_window_rows=3,
        min_train_rows=2,
        target_mode="direct_delta",
        quantiles=(0.1, 0.5, 0.9),
        horizons=(1,),
    )

    assert predictions["quantile"].tolist() == [0.1, 0.5, 0.9]
    assert predictions["origin_y"].tolist() == [16.0, 16.0, 16.0]
    assert predictions["y_pred"].tolist() == [18.0, 18.0, 18.0]
    assert predictions["prediction_space"].unique().tolist() == ["direct_delta"]


def test_evaluate_one_excludes_multi_horizon_targets_after_origin(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_path_quantile_baselines as script

    class MeanEstimator:
        def fit(self, _x, y):
            self.value = float(y.mean())
            self.rows = len(y)
            return self

        def predict(self, _x):
            return [self.value]

    monkeypatch.setattr(script, "quantile_estimator", lambda *_args, **_kwargs: MeanEstimator())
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
        model_family="lightgbm",
        feature_set="unit",
        features=["feat"],
        seed=7,
        train_window_rows=4,
        min_train_rows=2,
        target_mode="direct_delta",
        quantiles=(0.5,),
        horizons=(2,),
    )

    assert predictions["origin_ds"].tolist() == [pd.Timestamp("2024-01-05")]
    assert predictions["y_pred"].tolist() == [25.0]
    assert predictions["train_rows"].tolist() == [3]


def test_build_residual_calibrated_baseline_uses_prior_split_residuals() -> None:
    from scripts.experiments import run_eu_ets_path_quantile_baselines as script

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=6, freq="D"),
            "split": ["train", "train", "train", "validation", "validation", "holdout"],
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0],
            "y_h1": [11.0, 13.0, 16.0, 20.0, 25.0, float("nan")],
        }
    )

    baseline = script.build_residual_calibrated_baseline_for_split(
        frame,
        split="validation",
        quantiles=[0.1, 0.5, 0.9],
        horizons=[1],
        max_origins=1,
    )

    assert baseline["model"].unique().tolist() == ["residual_calibrated_persistence"]
    assert baseline["quantile"].tolist() == [0.1, 0.5, 0.9]
    assert baseline["origin_y"].tolist() == [16.0, 16.0, 16.0]
    assert baseline["y_pred"].tolist() == [17.2, 18.0, 18.8]
