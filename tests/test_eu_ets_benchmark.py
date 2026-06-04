from __future__ import annotations

import pandas as pd
import pytest

from pjm_forecast.eu_ets_benchmark import (
    build_daily_eua_features,
    run_daily_eua_baselines,
    run_daily_eua_ridge_benchmark,
)


def test_build_daily_eua_features_uses_prior_auction_days_only() -> None:
    daily = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=6, freq="D"),
            "y": [10.0, 20.0, 40.0, 80.0, 160.0, 320.0],
        }
    )

    features = build_daily_eua_features(daily, lags=(1, 3), rolling_windows=(3,))

    row = features.loc[features["ds"] == pd.Timestamp("2026-01-04")].iloc[0]
    assert row["y_lag_1"] == 40.0
    assert row["y_lag_3"] == 10.0
    assert row["y_roll_mean_3"] == 70.0 / 3.0


def test_build_daily_eua_features_adds_official_bid_pressure_lags() -> None:
    daily = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=4, freq="D"),
            "y": [10.0, 11.0, 13.0, 16.0],
            "bid_cover_ratio": [1.1, 1.2, 1.4, 1.8],
            "number_of_bids": [10.0, 12.0, 14.0, 18.0],
        }
    )

    features = build_daily_eua_features(daily, lags=(1,), rolling_windows=(2,))

    row = features.loc[features["ds"] == pd.Timestamp("2026-01-04")].iloc[0]
    assert row["bid_cover_ratio_lag_1"] == 1.4
    assert row["number_of_bids_lag_1"] == 14.0
    assert row["bid_cover_ratio_roll_mean_2"] == pytest.approx(1.3)


def test_run_daily_eua_baselines_returns_predictions_and_metrics() -> None:
    daily = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=8, freq="D"),
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0, 38.0],
        }
    )

    predictions, metrics = run_daily_eua_baselines(
        daily,
        split_date=pd.Timestamp("2026-01-06"),
        lags=(1, 3),
        rolling_windows=(3,),
    )

    assert set(predictions["model"]) == {"lag_1", "lag_3", "rolling_mean_3"}
    assert predictions["ds"].min() == pd.Timestamp("2026-01-06")
    assert set(metrics.columns) == {"model", "rows", "mae", "rmse", "direction_accuracy"}
    assert metrics["rows"].min() == 3
    assert metrics["mae"].notna().all()


def test_run_daily_eua_ridge_benchmark_trains_rolling_prior_windows() -> None:
    daily = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=12, freq="D"),
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0, 38.0, 46.0, 55.0, 65.0, 76.0],
            "auction_volume_tco2": [100.0, 100.0, 110.0, 115.0, 120.0, 130.0, 140.0, 150.0, 150.0, 160.0, 170.0, 180.0],
            "auction_event_count": [1] * 12,
        }
    )

    predictions, metrics = run_daily_eua_ridge_benchmark(
        daily,
        split_date=pd.Timestamp("2026-01-09"),
        train_window_rows=4,
        min_train_rows=4,
        lags=(1, 2),
        rolling_windows=(2,),
    )

    assert predictions["model"].unique().tolist() == ["ridge_lag_roll"]
    assert predictions["ds"].tolist() == [
        pd.Timestamp("2026-01-09"),
        pd.Timestamp("2026-01-10"),
        pd.Timestamp("2026-01-11"),
        pd.Timestamp("2026-01-12"),
    ]
    assert predictions["train_rows"].tolist() == [4, 4, 4, 4]
    assert (predictions["train_end"] < predictions["ds"]).all()
    assert metrics.loc[0, "model"] == "ridge_lag_roll"
    assert metrics.loc[0, "rows"] == 4
    assert metrics.loc[0, "mae"] >= 0.0


def test_run_daily_eua_ridge_benchmark_can_use_optional_official_signals() -> None:
    daily = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=12, freq="D"),
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0, 38.0, 46.0, 55.0, 65.0, 76.0],
            "bid_cover_ratio": [1.1, 1.2, 1.2, 1.3, 1.3, 1.5, 1.7, 1.8, 2.0, 2.2, 2.4, 2.6],
            "number_of_bids": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0, 38.0, 46.0, 55.0, 65.0, 76.0],
        }
    )

    predictions, metrics = run_daily_eua_ridge_benchmark(
        daily,
        split_date=pd.Timestamp("2026-01-09"),
        train_window_rows=4,
        min_train_rows=4,
        lags=(1, 2),
        rolling_windows=(2,),
        include_optional_signals=True,
        model_name="ridge_bid_pressure",
    )

    assert predictions["model"].unique().tolist() == ["ridge_bid_pressure"]
    assert metrics.loc[0, "model"] == "ridge_bid_pressure"
