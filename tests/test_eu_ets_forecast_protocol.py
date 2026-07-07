from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_target_values_and_restore_price_prediction_are_inverse_for_supported_modes() -> None:
    from pjm_forecast.eu_ets_forecast_protocol import restore_price_prediction, target_values

    frame = pd.DataFrame({"y": [100.0, 105.0], "y_h3": [104.0, 112.0]})

    direct_delta = target_values(frame, "y_h3", "direct_delta")
    log_return = target_values(frame, "y_h3", "log_return")

    assert direct_delta.tolist() == [4.0, 7.0]
    assert restore_price_prediction(105.0, 7.0, "direct_delta") == 112.0
    assert restore_price_prediction(105.0, log_return.iloc[1], "log_return") == 112.0
    assert restore_price_prediction(105.0, 112.0, "level") == 112.0


def test_horizon_safe_training_frame_excludes_targets_after_origin() -> None:
    from pjm_forecast.eu_ets_forecast_protocol import horizon_safe_training_frame

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=7, freq="D"),
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0],
            "y_h2": [13.0, 16.0, 20.0, 25.0, 31.0, np.nan, np.nan],
        }
    )

    train_frame = horizon_safe_training_frame(frame, origin_index=4, horizon=2, train_window_rows=4)

    assert train_frame.index.tolist() == [0, 1, 2]
    assert train_frame["ds"].tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]


def test_horizon_safe_training_frame_keeps_h1_behavior() -> None:
    from pjm_forecast.eu_ets_forecast_protocol import horizon_safe_training_frame

    frame = pd.DataFrame({"y": [10.0, 11.0, 13.0, 16.0, 20.0]})

    train_frame = horizon_safe_training_frame(frame, origin_index=4, horizon=1, train_window_rows=3)

    assert train_frame.index.tolist() == [1, 2, 3]


def test_horizon_safe_training_frame_rejects_invalid_horizon() -> None:
    from pjm_forecast.eu_ets_forecast_protocol import horizon_safe_training_frame

    with pytest.raises(ValueError, match="positive"):
        horizon_safe_training_frame(pd.DataFrame({"y": [1.0]}), origin_index=0, horizon=0, train_window_rows=1)
