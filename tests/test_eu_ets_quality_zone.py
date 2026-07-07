from __future__ import annotations

import pandas as pd


def test_quality_zone_marks_candidate_when_validation_beats_baseline() -> None:
    from pjm_forecast.eu_ets_quality_zone import quality_zone_rows

    metrics = pd.DataFrame(
        [
            {
                "split": "validation",
                "model": "rolling_empirical",
                "model_family": "naive",
                "feature_set": "rolling_empirical",
                "horizon": "h20",
                "mean_pinball_loss": 1.00,
                "winkler_score_0.10_0.90": 5.00,
                "coverage_0.10_0.90": 0.80,
                "quantile_crossing_rate": 0.0,
            },
            {
                "split": "validation",
                "model": "nhits_h20",
                "model_family": "nhits",
                "feature_set": "auction_ohlcv",
                "horizon": "h20",
                "mean_pinball_loss": 0.98,
                "winkler_score_0.10_0.90": 4.80,
                "coverage_0.10_0.90": 0.81,
                "quantile_crossing_rate": 0.0,
            },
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
