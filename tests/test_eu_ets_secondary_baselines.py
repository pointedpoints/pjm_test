from __future__ import annotations

import pandas as pd
import pytest

from pjm_forecast.eu_ets_secondary_baselines import (
    evaluate_secondary_baselines,
    tune_secondary_baseline_params,
)


def _supervised_frame() -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2023-01-01", periods=80, freq="D")
    for index, ds in enumerate(dates):
        y = 50.0 + index * 0.2
        rows.append(
            {
                "unique_id": "EU_ETS_EUA_SECONDARY_ICE_CLOSEST_DEC_PROXY",
                "ds": ds,
                "split": "train" if index < 45 else "validation" if index < 60 else "test",
                "y": y,
                "y_h1": y + 0.2,
                "y_h2": y + 0.4,
                "y_h3": y + 0.6,
                "y_h4": y + 0.8,
                "y_h5": y + 1.0,
                "dayofweek_sin": 0.0,
                "dayofweek_cos": 1.0,
                "month_sin": 0.5,
                "month_cos": 0.5,
                "is_month_start": int(ds.day == 1),
                "is_month_end": int(ds.is_month_end),
                "y_lag1": y - 0.2,
                "y_lag5": y - 1.0,
                "y_lag10": y - 2.0,
                "y_return_1d_lag1": 0.004,
                "y_return_5d_lag1": 0.02,
                "y_roll5_mean_lag1": y - 0.6,
                "y_roll5_std_lag1": 0.1,
                "y_roll10_mean_lag1": y - 1.1,
                "y_roll10_std_lag1": 0.2,
                "y_roll20_mean_lag1": y - 2.1,
                "y_roll20_std_lag1": 0.3,
                "auction_today": int(index % 3 == 0),
                "auction_events": int(index % 3 == 0),
                "auction_price_vwap_today": y if index % 3 == 0 else 0.0,
                "auction_volume_today_tco2": 100.0 if index % 3 == 0 else 0.0,
                "auction_cover_ratio_today": 2.0 if index % 3 == 0 else 0.0,
                "last_auction_price_vwap": y - 0.1,
                "last_auction_volume_tco2": 100.0,
                "last_auction_cover_ratio": 2.0,
                "days_since_last_auction_calendar": index % 3,
                "days_since_last_auction_trading": index % 3,
                "auction_count_roll5": 2.0,
                "auction_volume_roll5_tco2": 200.0,
                "auction_price_vwap_roll5_mean": y - 0.3,
                "auction_cover_ratio_roll5_mean": 2.0,
                "futr_auction_h1": int((index + 1) % 3 == 0),
                "futr_auction_h2": int((index + 2) % 3 == 0),
                "futr_auction_h3": int((index + 3) % 3 == 0),
                "futr_auction_h4": int((index + 4) % 3 == 0),
                "futr_auction_h5": int((index + 5) % 3 == 0),
                "futr_auction_volume_h1_tco2": 100.0,
                "futr_auction_volume_h2_tco2": 100.0,
                "futr_auction_volume_h3_tco2": 100.0,
                "futr_auction_volume_h4_tco2": 100.0,
                "futr_auction_volume_h5_tco2": 100.0,
                "futr_auction_count_next5": 2.0,
                "futr_auction_volume_next5_tco2": 200.0,
                "has_next_auction_within5": 1,
                "days_to_next_auction_trading_within5": 1.0,
            }
        )
    return pd.DataFrame(rows)


def test_evaluate_secondary_baselines_returns_horizon_metrics_and_prior_train_windows() -> None:
    frame = _supervised_frame()

    predictions, metrics = evaluate_secondary_baselines(
        frame,
        models=("random_walk", "moving_average_5", "ridge_price_only", "ridge_price_auction_schedule"),
        split="test",
        train_window_rows=30,
        min_train_rows=20,
        ridge_alpha=1.0,
    )

    assert {"random_walk", "moving_average_5", "ridge_price_only", "ridge_price_auction_schedule"} <= set(
        predictions["model"]
    )
    assert set(predictions["horizon"]) == {1, 2, 3, 4, 5}
    assert (predictions["train_end"] < predictions["ds"]).all()
    trained = predictions[predictions["model"].str.startswith("ridge_")].copy()
    assert (
        pd.to_datetime(trained["train_end"]) + pd.to_timedelta(trained["horizon"].astype(int), unit="D")
        <= pd.to_datetime(trained["ds"])
    ).all()
    assert predictions["train_rows"].min() >= 20
    assert {"overall", "h1", "h2", "h3", "h4", "h5"} <= set(metrics["horizon"])
    assert {"mae", "rmse", "smape", "direction_accuracy"} <= set(metrics.columns)


def test_tune_secondary_baseline_params_uses_validation_mae() -> None:
    frame = _supervised_frame()

    tuned = tune_secondary_baseline_params(
        frame,
        train_window_rows=30,
        min_train_rows=20,
        ridge_alphas=(0.1, 1.0),
        xgboost_param_grid=(),
    )

    assert tuned["ridge_alpha"] in {0.1, 1.0}
    assert tuned["selection_metric"] == "overall_mae"
    assert tuned["validation_rows"] > 0


def test_xgboost_baseline_reports_clear_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _supervised_frame()

    real_import = __import__

    def blocked_import(name, *args, **kwargs):
        if name == "xgboost":
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked_import)

    with pytest.raises(ImportError, match=r"python -m pip install -e .\[dev,ml\]"):
        evaluate_secondary_baselines(
            frame,
            models=("xgboost_price_only",),
            split="test",
            train_window_rows=30,
            min_train_rows=20,
        )


def test_xgboost_baseline_accepts_object_typed_single_row_features() -> None:
    frame = _supervised_frame()
    object_frame = frame.copy()
    feature_columns = [
        "dayofweek_sin",
        "dayofweek_cos",
        "month_sin",
        "month_cos",
        "is_month_start",
        "is_month_end",
        "y_lag1",
        "y_lag5",
        "y_lag10",
        "y_return_1d_lag1",
        "y_return_5d_lag1",
        "y_roll5_mean_lag1",
        "y_roll5_std_lag1",
        "y_roll10_mean_lag1",
        "y_roll10_std_lag1",
        "y_roll20_mean_lag1",
        "y_roll20_std_lag1",
    ]
    object_frame = object_frame.astype({column: object for column in feature_columns})

    predictions, metrics = evaluate_secondary_baselines(
        object_frame,
        models=("xgboost_price_only",),
        split="test",
        train_window_rows=30,
        min_train_rows=20,
        xgboost_params={"n_estimators": 8, "max_depth": 2, "learning_rate": 0.1},
    )

    assert not predictions.empty
    assert not metrics.empty
