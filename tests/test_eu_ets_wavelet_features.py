from __future__ import annotations

import numpy as np
import pandas as pd


def test_rolling_wavelet_features_do_not_change_when_future_prices_change() -> None:
    from pjm_forecast.eu_ets_wavelet_features import add_rolling_wavelet_features

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=12, freq="D"),
            "y": [10.0, 10.5, 10.2, 10.8, 11.0, 11.4, 11.2, 11.7, 12.0, 12.2, 12.1, 12.5],
        }
    )
    mutated = frame.copy()
    mutated.loc[8:, "y"] = mutated.loc[8:, "y"] + 1000.0

    base_features = add_rolling_wavelet_features(frame, window=8, level=2)
    mutated_features = add_rolling_wavelet_features(mutated, window=8, level=2)

    feature_columns = [
        "wavelet_denoised_y",
        "wavelet_residual_y",
        "wavelet_detail_energy_y",
        "wavelet_trend_slope_y",
    ]
    pd.testing.assert_frame_equal(
        base_features.loc[:7, feature_columns],
        mutated_features.loc[:7, feature_columns],
        check_dtype=False,
    )


def test_rolling_wavelet_features_are_stable_for_constant_series() -> None:
    from pjm_forecast.eu_ets_wavelet_features import add_rolling_wavelet_features

    frame = pd.DataFrame({"y": np.repeat(42.0, 10)})
    features = add_rolling_wavelet_features(frame, window=8, level=2)
    last = features.iloc[-1]

    assert abs(last["wavelet_denoised_y"] - 42.0) < 1e-12
    assert abs(last["wavelet_residual_y"]) < 1e-12
    assert abs(last["wavelet_detail_energy_y"]) < 1e-12
    assert abs(last["wavelet_trend_slope_y"]) < 1e-12


def test_tree_wavelet_feature_set_includes_rolling_wavelet_columns() -> None:
    from scripts.experiments import run_eu_ets_tree_power_baselines as script

    features = script.feature_columns("auction_ohlcv_wavelet", [])

    assert "wavelet_denoised_y" in features
    assert "wavelet_residual_y" in features
    assert "wavelet_detail_energy_y" in features
    assert "origin_high_low_range" in features
    assert "last_auction_price_vwap" in features
