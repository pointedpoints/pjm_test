from __future__ import annotations

import numpy as np
import pandas as pd


def test_pinball_loss_uses_asymmetric_quantile_penalty() -> None:
    from pjm_forecast.eu_ets_path_quantile import pinball_loss

    y_true = pd.Series([10.0, 10.0])
    y_pred = pd.Series([9.0, 12.0])

    losses = pinball_loss(y_true, y_pred, 0.1)

    assert losses.tolist() == [0.1, 1.8]


def test_quantile_metric_rows_reports_point_and_interval_quality() -> None:
    from pjm_forecast.eu_ets_path_quantile import quantile_metric_rows

    predictions = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "quantile_a",
                "model_family": "lightgbm_quantile",
                "feature_set": "auction",
                "target_mode": "direct_delta",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "quantile": 0.1,
                "y_pred": 11.0,
            },
            {
                "split": "test",
                "model": "quantile_a",
                "model_family": "lightgbm_quantile",
                "feature_set": "auction",
                "target_mode": "direct_delta",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "quantile": 0.5,
                "y_pred": 12.5,
            },
            {
                "split": "test",
                "model": "quantile_a",
                "model_family": "lightgbm_quantile",
                "feature_set": "auction",
                "target_mode": "direct_delta",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "quantile": 0.9,
                "y_pred": 13.0,
            },
        ]
    )

    metrics = quantile_metric_rows(predictions)
    overall = metrics[metrics["horizon"].eq("overall")].iloc[0]
    h1 = metrics[metrics["horizon"].eq("h1")].iloc[0]

    assert overall["rows"] == 1
    assert overall["median_mae"] == 0.5
    assert np.isclose(overall["mean_pinball_loss"], (0.1 + 0.25 + 0.1) / 3.0)
    assert overall["coverage_0.10_0.90"] == 1.0
    assert overall["mean_interval_width_0.10_0.90"] == 2.0
    assert h1["median_mae"] == 0.5


def test_quantile_metric_rows_reports_crossing_rate() -> None:
    from pjm_forecast.eu_ets_path_quantile import quantile_metric_rows

    rows = []
    for origin, predictions in [
        ("2024-01-01", {0.1: 13.0, 0.5: 12.0, 0.9: 14.0}),
        ("2024-01-02", {0.1: 9.0, 0.5: 10.0, 0.9: 11.0}),
    ]:
        for quantile, prediction in predictions.items():
            rows.append(
                {
                    "split": "test",
                    "model": "quantile_a",
                    "origin_ds": origin,
                    "target_ds": pd.Timestamp(origin) + pd.Timedelta(days=1),
                    "ds": pd.Timestamp(origin) + pd.Timedelta(days=1),
                    "horizon": 1,
                    "origin_y": 10.0,
                    "y": 11.0,
                    "quantile": quantile,
                    "y_pred": prediction,
                }
            )

    metrics = quantile_metric_rows(pd.DataFrame(rows))
    overall = metrics[metrics["horizon"].eq("overall")].iloc[0]
    h1 = metrics[metrics["horizon"].eq("h1")].iloc[0]

    assert overall["quantile_crossing_rate"] == 0.5
    assert h1["quantile_crossing_rate"] == 0.5


def test_build_path_persistence_quantiles_deduplicates_forecast_grid() -> None:
    from pjm_forecast.eu_ets_path_quantile import build_path_persistence_quantiles

    predictions = pd.DataFrame(
        [
            {
                "split": "validation",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 11.0,
                "model": "model_a",
                "quantile": 0.5,
                "y_pred": 11.0,
            },
            {
                "split": "validation",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 11.0,
                "model": "model_b",
                "quantile": 0.5,
                "y_pred": 12.0,
            },
        ]
    )

    baseline = build_path_persistence_quantiles(predictions, quantiles=[0.1, 0.5, 0.9])

    assert len(baseline) == 3
    assert baseline["model"].unique().tolist() == ["path_persistence"]
    assert baseline["y_pred"].tolist() == [10.0, 10.0, 10.0]
    assert baseline["quantile"].tolist() == [0.1, 0.5, 0.9]


def test_residual_calibrated_persistence_uses_calibration_residuals_by_horizon() -> None:
    from pjm_forecast.eu_ets_path_quantile import build_residual_calibrated_persistence_quantiles

    calibration = pd.DataFrame(
        [
            {
                "split": "validation",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 9.0,
            },
            {
                "split": "validation",
                "origin_ds": "2024-01-02",
                "target_ds": "2024-01-03",
                "ds": "2024-01-03",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 11.0,
            },
            {
                "split": "validation",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-03",
                "ds": "2024-01-03",
                "horizon": 2,
                "origin_y": 10.0,
                "y": 8.0,
            },
            {
                "split": "validation",
                "origin_ds": "2024-01-02",
                "target_ds": "2024-01-04",
                "ds": "2024-01-04",
                "horizon": 2,
                "origin_y": 10.0,
                "y": 12.0,
            },
        ]
    )
    forecast_grid = pd.DataFrame(
        [
            {
                "split": "test",
                "origin_ds": "2024-02-01",
                "target_ds": "2024-02-02",
                "ds": "2024-02-02",
                "horizon": 1,
                "origin_y": 20.0,
                "y": 22.0,
            },
            {
                "split": "test",
                "origin_ds": "2024-02-01",
                "target_ds": "2024-02-03",
                "ds": "2024-02-03",
                "horizon": 2,
                "origin_y": 20.0,
                "y": 23.0,
            },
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


def test_rolling_empirical_quantile_baseline_uses_only_past_rows() -> None:
    from pjm_forecast.eu_ets_path_quantile import build_rolling_empirical_quantile_predictions

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=6, freq="D"),
            "split": ["train", "train", "train", "validation", "validation", "holdout"],
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0],
            "y_h1": [11.0, 13.0, 16.0, 20.0, 25.0, np.nan],
        }
    )

    baseline = build_rolling_empirical_quantile_predictions(
        frame,
        split="validation",
        quantiles=[0.5],
        horizons=[1],
        train_window_rows=3,
        min_train_rows=2,
        target_mode="direct_delta",
    )

    assert len(baseline) == 2
    assert baseline["origin_ds"].tolist() == [pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05")]
    assert baseline["y_pred"].tolist() == [18.0, 23.0]
    assert baseline["model"].unique().tolist() == ["rolling_empirical_quantile_direct_delta_w3"]


def test_rolling_empirical_quantile_excludes_horizon_targets_after_origin() -> None:
    from pjm_forecast.eu_ets_path_quantile import build_rolling_empirical_quantile_predictions

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=7, freq="D"),
            "split": ["train", "train", "train", "train", "validation", "holdout", "holdout"],
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0],
            "y_h2": [13.0, 16.0, 20.0, 25.0, 31.0, np.nan, np.nan],
        }
    )

    baseline = build_rolling_empirical_quantile_predictions(
        frame,
        split="validation",
        quantiles=[0.5],
        horizons=[2],
        train_window_rows=4,
        min_train_rows=2,
        target_mode="direct_delta",
    )

    assert len(baseline) == 1
    assert baseline["origin_ds"].tolist() == [pd.Timestamp("2024-01-05")]
    assert baseline["y_pred"].tolist() == [25.0]
    assert baseline["train_rows"].tolist() == [3]
