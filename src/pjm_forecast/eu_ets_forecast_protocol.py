from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_MODES = {"level", "direct_delta", "log_return"}


def target_column_for_horizon(horizon: int) -> str:
    value = int(horizon)
    if value < 1:
        raise ValueError(f"Horizon must be a positive integer, got {horizon!r}.")
    return f"y_h{value}"


def horizon_safe_training_frame(
    frame: pd.DataFrame,
    *,
    origin_index: int,
    horizon: int,
    train_window_rows: int,
) -> pd.DataFrame:
    horizon_value = int(horizon)
    if horizon_value < 1:
        raise ValueError(f"Horizon must be a positive integer, got {horizon!r}.")
    safe_train_end = int(origin_index) - horizon_value + 1
    if safe_train_end <= 0:
        return frame.iloc[:0].copy()
    return frame.iloc[:safe_train_end].tail(int(train_window_rows)).copy()


def target_values(frame: pd.DataFrame, target_column: str, target_mode: str) -> pd.Series:
    target = frame[target_column].astype(float)
    origin = frame["y"].astype(float)
    if target_mode == "level":
        return target
    if target_mode == "direct_delta":
        return target - origin
    if target_mode == "log_return":
        if (target <= 0.0).any() or (origin <= 0.0).any():
            raise ValueError("log_return target mode requires positive origin and target prices.")
        return np.log(target / origin)
    raise ValueError(f"Unknown target_mode={target_mode!r}; expected one of {sorted(TARGET_MODES)}.")


def restore_price_prediction(origin_y: float, raw_prediction: float, target_mode: str) -> float:
    if target_mode == "level":
        return float(raw_prediction)
    if target_mode == "direct_delta":
        return float(origin_y + raw_prediction)
    if target_mode == "log_return":
        return float(origin_y * np.exp(raw_prediction))
    raise ValueError(f"Unknown target_mode={target_mode!r}; expected one of {sorted(TARGET_MODES)}.")


def target_ds_for_horizon(frame: pd.DataFrame, *, origin_index: int, horizon: int) -> pd.Timestamp:
    target_index = int(origin_index) + int(horizon)
    if target_index >= len(frame):
        return pd.NaT
    return pd.Timestamp(frame["ds"].iloc[target_index])
