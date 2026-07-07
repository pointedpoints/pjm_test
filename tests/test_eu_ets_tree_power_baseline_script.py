from __future__ import annotations

import argparse
import json

import pandas as pd


def test_tree_feature_set_labels_separate_auction_and_selection_backed_runs(tmp_path) -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    selected_power = ["power_da_de_lu_mean_lag1", "power_da_fr_mean_lag1"]

    auction_features = script.feature_columns("auction", selected_power)
    ohlcv_features = script.feature_columns("ohlcv", selected_power)
    auction_ohlcv_features = script.feature_columns("auction_ohlcv", selected_power)
    combined_features = script.feature_columns("combined_top30", selected_power)
    balanced_features = script.feature_columns("balanced_price15_fund30", selected_power)

    assert "last_auction_price_vwap" in auction_features
    assert "origin_high_low_range" in ohlcv_features
    assert "last_auction_price_vwap" not in ohlcv_features
    assert "origin_high_low_range" in auction_ohlcv_features
    assert "last_auction_price_vwap" in auction_ohlcv_features
    assert selected_power[0] not in auction_features
    assert selected_power[0] in combined_features
    assert selected_power[1] in balanced_features
    assert len(combined_features) == len(set(combined_features))


def test_tree_script_manifest_records_run_matrix_and_selection_json(tmp_path) -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps({"selected_features": ["power_da_de_lu_mean_lag1"]}), encoding="utf-8")
    args = argparse.Namespace(
        supervised_input="supervised.csv",
        power_input="power.csv",
        output_dir=tmp_path,
        train_window_rows=600,
        min_train_rows=500,
        seeds=[7, 11],
        models=["xgboost"],
        feature_sets=["combined_top30"],
        target_modes=["level", "direct_delta"],
        splits=["validation"],
        selection_jsons=[f"combined_top30={selection_path}"],
    )

    manifest = script.build_manifest(
        args,
        rows=100,
        date_min="2020-01-01",
        date_max="2026-01-01",
        selected_features_by_set={"combined_top30": ["power_da_de_lu_mean_lag1"]},
    )

    assert manifest["runs"] == [
        {
            "split": "validation",
            "seed": 7,
            "model_family": "xgboost",
            "feature_set": "combined_top30",
            "target_mode": "level",
            "train_window_rows": 600,
        },
        {
            "split": "validation",
            "seed": 7,
            "model_family": "xgboost",
            "feature_set": "combined_top30",
            "target_mode": "direct_delta",
            "train_window_rows": 600,
        },
        {
            "split": "validation",
            "seed": 11,
            "model_family": "xgboost",
            "feature_set": "combined_top30",
            "target_mode": "level",
            "train_window_rows": 600,
        },
        {
            "split": "validation",
            "seed": 11,
            "model_family": "xgboost",
            "feature_set": "combined_top30",
            "target_mode": "direct_delta",
            "train_window_rows": 600,
        },
    ]
    assert manifest["target_modes"] == ["level", "direct_delta"]
    assert manifest["selection_jsons"]["combined_top30"].endswith("selection.json")


def test_tree_script_uses_available_combined_top60_selection_filename() -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    assert script.DEFAULT_SELECTION_JSONS["combined_top60"].name == (
        "power_fundamentals_core_feature_selection_train_only_top60.json"
    )


def test_target_mode_transforms_use_direct_horizon_delta_not_recursive_delta() -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    train_ready = __import__("pandas").DataFrame(
        {
            "y": [100.0, 105.0],
            "y_h3": [104.0, 112.0],
        }
    )

    direct_delta = script.target_values(train_ready, "y_h3", "direct_delta")
    log_return = script.target_values(train_ready, "y_h3", "log_return")

    assert direct_delta.tolist() == [4.0, 7.0]
    assert script.restore_price_prediction(105.0, 7.0, "direct_delta") == 112.0
    assert script.restore_price_prediction(105.0, log_return.iloc[1], "log_return") == 112.0


def test_evaluate_one_respects_horizon_filter_without_requiring_h2_to_h5(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    class LastTargetEstimator:
        def fit(self, _x, y):
            self.value = float(y.iloc[-1])
            return self

        def predict(self, _x):
            return [self.value]

    monkeypatch.setattr(script, "estimator", lambda _model_family, _seed: LastTargetEstimator())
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
        model_family="xgboost",
        feature_set="unit",
        features=["feat"],
        seed=7,
        train_window_rows=3,
        min_train_rows=2,
        target_mode="level",
        horizons=(1,),
    )

    assert predictions["horizon"].tolist() == [1]
    assert predictions["target_ds"].tolist() == [pd.Timestamp("2024-01-05")]


def test_evaluate_one_excludes_multi_horizon_targets_after_origin(monkeypatch) -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    class MeanTargetEstimator:
        def fit(self, _x, y):
            self.value = float(y.mean())
            return self

        def predict(self, _x):
            return [self.value]

    monkeypatch.setattr(script, "estimator", lambda _model_family, _seed: MeanTargetEstimator())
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
        model_family="xgboost",
        feature_set="unit",
        features=["feat"],
        seed=7,
        train_window_rows=4,
        min_train_rows=2,
        target_mode="direct_delta",
        horizons=(2,),
    )

    assert predictions["origin_ds"].tolist() == [pd.Timestamp("2024-01-05")]
    assert predictions["y_pred"].tolist() == [25.0]
    assert predictions["train_rows"].tolist() == [3]
