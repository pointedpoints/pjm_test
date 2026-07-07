from __future__ import annotations

from math import sqrt
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from pjm_forecast.eu_ets_forecast_protocol import (
    horizon_safe_training_frame,
    restore_price_prediction,
    target_column_for_horizon,
    target_ds_for_horizon,
    target_values,
)


GRID_COLUMNS = ["split", "origin_ds", "target_ds", "ds", "horizon"]
DEFAULT_INTERVAL_PAIRS = ((0.10, 0.90),)


def pinball_loss(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray, quantile: float) -> pd.Series:
    q = float(quantile)
    if q <= 0.0 or q >= 1.0:
        raise ValueError(f"quantile must be within (0, 1), got {quantile!r}.")
    actual = pd.Series(y_true, dtype=float)
    predicted = pd.Series(y_pred, dtype=float)
    residual = actual - predicted
    return pd.Series(np.maximum(q * residual, (q - 1.0) * residual), index=actual.index)


def quantile_metric_rows(
    predictions: pd.DataFrame,
    *,
    interval_pairs: Sequence[tuple[float, float]] = DEFAULT_INTERVAL_PAIRS,
) -> pd.DataFrame:
    required = {"split", "model", "horizon", "y", "y_pred", "quantile"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Quantile predictions are missing required columns: {sorted(missing)}")

    frame = _normalise_quantile_frame(predictions)
    group_columns = [
        column
        for column in ["split", "model", "model_family", "feature_set", "target_mode", "seed", "train_window_rows"]
        if column in frame.columns
    ]
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        payload = dict(zip(group_columns, keys if isinstance(keys, tuple) else (keys,)))
        rows.append({**payload, "horizon": "overall", **_quantile_payload(group, interval_pairs=interval_pairs)})
        for horizon, horizon_group in group.groupby("horizon", sort=True):
            rows.append(
                {
                    **payload,
                    "horizon": f"h{int(horizon)}",
                    **_quantile_payload(horizon_group, interval_pairs=interval_pairs),
                }
            )
    return pd.DataFrame(rows).reset_index(drop=True)


def build_path_persistence_quantiles(
    predictions: pd.DataFrame,
    *,
    quantiles: Iterable[float],
    model_name: str = "path_persistence",
) -> pd.DataFrame:
    required = {"split", "horizon", "origin_y", "y"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions frame is missing required columns for path persistence: {sorted(missing)}")

    frame = _normalise_prediction_grid(predictions).dropna(subset=["origin_y", "y"]).copy()
    quantile_values = _normalise_quantiles(quantiles)
    if frame.empty:
        return _empty_quantile_prediction_frame()

    dedup = frame.drop_duplicates(subset=GRID_COLUMNS, keep="first")
    rows: list[dict[str, object]] = []
    for row in dedup.itertuples(index=False):
        for quantile in quantile_values:
            rows.append(
                {
                    "origin_ds": row.origin_ds,
                    "target_ds": row.target_ds,
                    "ds": row.ds,
                    "horizon": int(row.horizon),
                    "origin_y": float(row.origin_y),
                    "y": float(row.y),
                    "quantile": float(quantile),
                    "y_pred": float(row.origin_y),
                    "model": model_name,
                    "model_family": "naive",
                    "feature_set": "path_persistence",
                    "target_mode": "persistence",
                    "split": row.split,
                    "seed": -1,
                }
            )
    return pd.DataFrame(rows).sort_values(["split", "origin_ds", "horizon", "quantile"]).reset_index(drop=True)


def build_residual_calibrated_persistence_quantiles(
    forecast_grid: pd.DataFrame,
    calibration_grid: pd.DataFrame,
    *,
    quantiles: Iterable[float],
    model_name: str = "residual_calibrated_persistence",
) -> pd.DataFrame:
    required_forecast = {"split", "horizon", "origin_ds", "target_ds", "ds", "origin_y", "y"}
    required_calibration = {"horizon", "origin_y", "y"}
    missing_forecast = required_forecast - set(forecast_grid.columns)
    missing_calibration = required_calibration - set(calibration_grid.columns)
    if missing_forecast:
        raise ValueError(f"Forecast grid is missing required columns: {sorted(missing_forecast)}")
    if missing_calibration:
        raise ValueError(f"Calibration grid is missing required columns: {sorted(missing_calibration)}")

    quantile_values = _normalise_quantiles(quantiles)
    calibration = _normalise_prediction_grid(calibration_grid).dropna(subset=["horizon", "origin_y", "y"]).copy()
    calibration["residual"] = calibration["y"].astype(float) - calibration["origin_y"].astype(float)
    forecast = _normalise_prediction_grid(forecast_grid).dropna(subset=["horizon", "origin_y", "y"]).copy()

    rows: list[dict[str, object]] = []
    for horizon, horizon_forecast in forecast.groupby("horizon", sort=True):
        horizon_calibration = calibration.loc[calibration["horizon"].astype(int).eq(int(horizon))]
        if horizon_calibration.empty:
            continue
        residuals = horizon_calibration["residual"].to_numpy(dtype=float)
        residual_quantiles = {quantile: float(np.quantile(residuals, quantile)) for quantile in quantile_values}
        for row in horizon_forecast.drop_duplicates(subset=GRID_COLUMNS).itertuples(index=False):
            for quantile in quantile_values:
                rows.append(
                    {
                        "origin_ds": row.origin_ds,
                        "target_ds": row.target_ds,
                        "ds": row.ds,
                        "horizon": int(row.horizon),
                        "origin_y": float(row.origin_y),
                        "y": float(row.y),
                        "quantile": float(quantile),
                        "y_pred": float(row.origin_y) + residual_quantiles[quantile],
                        "model": model_name,
                        "model_family": "naive",
                        "feature_set": "residual_calibrated_persistence",
                        "target_mode": "persistence_residual",
                        "split": row.split,
                        "seed": -1,
                        "train_rows": int(len(horizon_calibration)),
                    }
                )
    if not rows:
        return _empty_quantile_prediction_frame()
    return pd.DataFrame(rows).sort_values(["split", "origin_ds", "horizon", "quantile"]).reset_index(drop=True)


def build_rolling_empirical_quantile_predictions(
    frame: pd.DataFrame,
    *,
    split: str,
    quantiles: Iterable[float],
    horizons: Iterable[int],
    train_window_rows: int,
    min_train_rows: int,
    target_mode: str = "direct_delta",
    model_name: str | None = None,
) -> pd.DataFrame:
    required = {"ds", "split", "y"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Frame is missing required columns for rolling empirical quantiles: {sorted(missing)}")
    if train_window_rows < min_train_rows:
        raise ValueError("train_window_rows must be greater than or equal to min_train_rows.")

    data = frame.copy()
    data["ds"] = pd.to_datetime(data["ds"], utc=False)
    data = data.sort_values("ds").reset_index(drop=True)
    quantile_values = _normalise_quantiles(quantiles)
    horizon_values = sorted({int(value) for value in horizons})
    if any(value < 1 for value in horizon_values):
        raise ValueError(f"horizons must be positive integers, got {horizon_values!r}.")

    name = model_name or f"rolling_empirical_quantile_{target_mode}_w{int(train_window_rows)}"
    rows: list[dict[str, object]] = []
    split_rows = data.loc[data["split"].astype(str).eq(split)]
    for row_index, origin_row in split_rows.iterrows():
        for horizon in horizon_values:
            target_column = target_column_for_horizon(horizon)
            if target_column not in data.columns:
                raise ValueError(f"Target column {target_column!r} is missing for horizon {horizon}.")
            train_frame = horizon_safe_training_frame(
                data,
                origin_index=int(row_index),
                horizon=int(horizon),
                train_window_rows=int(train_window_rows),
            )
            if len(train_frame) < min_train_rows:
                continue
            train_ready = train_frame.dropna(subset=["y", target_column])
            if len(train_ready) < min_train_rows or pd.isna(origin_row.get(target_column)):
                continue
            target_distribution = target_values(train_ready, target_column=target_column, target_mode=target_mode)
            target_ds = target_ds_for_horizon(data, origin_index=int(row_index), horizon=int(horizon))
            for quantile in quantile_values:
                raw_prediction = float(np.quantile(target_distribution.to_numpy(dtype=float), quantile))
                rows.append(
                    {
                        "origin_ds": origin_row["ds"],
                        "target_ds": target_ds,
                        "ds": target_ds,
                        "horizon": int(horizon),
                        "origin_y": float(origin_row["y"]),
                        "y": float(origin_row[target_column]),
                        "quantile": float(quantile),
                        "y_pred": restore_price_prediction(float(origin_row["y"]), raw_prediction, target_mode),
                        "model": name,
                        "model_family": "naive",
                        "feature_set": "rolling_empirical",
                        "target_mode": target_mode,
                        "prediction_space": target_mode,
                        "raw_prediction": raw_prediction,
                        "split": split,
                        "seed": -1,
                        "train_window_rows": int(train_window_rows),
                        "train_rows": int(len(train_ready)),
                    }
                )
    if not rows:
        return _empty_quantile_prediction_frame()
    return pd.DataFrame(rows).sort_values(["split", "origin_ds", "horizon", "quantile"]).reset_index(drop=True)


def _quantile_payload(
    frame: pd.DataFrame,
    *,
    interval_pairs: Sequence[tuple[float, float]],
) -> dict[str, object]:
    work = frame.dropna(subset=["y", "y_pred", "quantile"]).copy()
    if work.empty:
        return {
            "rows": 0,
            "mean_pinball_loss": np.nan,
            "median_mae": np.nan,
            "median_rmse": np.nan,
            "median_smape": np.nan,
            "quantile_crossing_rate": np.nan,
        }
    work["pinball_loss"] = [
        float(pinball_loss(pd.Series([actual]), pd.Series([predicted]), quantile).iloc[0])
        for actual, predicted, quantile in zip(work["y"], work["y_pred"], work["quantile"])
    ]
    grid_count = int(work.drop_duplicates(subset=GRID_COLUMNS).shape[0])
    payload: dict[str, object] = {
        "rows": grid_count,
        "quantile_rows": int(len(work)),
        "mean_pinball_loss": float(work["pinball_loss"].mean()),
        "quantile_crossing_rate": _quantile_crossing_rate(work),
    }
    median = work.loc[np.isclose(work["quantile"].astype(float), 0.5)].copy()
    if median.empty:
        payload.update({"median_mae": np.nan, "median_rmse": np.nan, "median_smape": np.nan})
    else:
        errors = median["y_pred"].astype(float) - median["y"].astype(float)
        denominator = median["y_pred"].abs() + median["y"].abs()
        persistence_errors = median["origin_y"].astype(float) - median["y"].astype(float) if "origin_y" in median.columns else pd.Series(np.nan, index=median.index)
        persistence_mae = float(persistence_errors.abs().mean()) if persistence_errors.notna().any() else np.nan
        median_mae = float(errors.abs().mean())
        payload.update(
            {
                "median_mae": median_mae,
                "median_rmse": float(sqrt(float((errors**2).mean()))),
                "median_smape": float((2.0 * errors.abs() / denominator.replace(0.0, np.nan)).mean() * 100.0),
                "persistence_mae": persistence_mae,
                "median_skill_mae_vs_persistence": 1.0 - median_mae / persistence_mae
                if pd.notna(persistence_mae) and persistence_mae > 0.0
                else np.nan,
            }
        )
    payload.update(_interval_payload(work, interval_pairs=interval_pairs))
    return payload


def _quantile_crossing_rate(frame: pd.DataFrame) -> float:
    pivot = frame.pivot_table(index=GRID_COLUMNS, columns="quantile", values="y_pred", aggfunc="mean")
    quantile_columns = sorted(column for column in pivot.columns if isinstance(column, (float, int)))
    if len(quantile_columns) < 2:
        return np.nan
    ordered = pivot.loc[:, quantile_columns].dropna(how="any")
    if ordered.empty:
        return np.nan
    crossings = ordered.diff(axis=1).iloc[:, 1:].lt(0.0).any(axis=1)
    return float(crossings.mean())


def _interval_payload(
    frame: pd.DataFrame,
    *,
    interval_pairs: Sequence[tuple[float, float]],
) -> dict[str, object]:
    payload: dict[str, object] = {}
    index_columns = GRID_COLUMNS
    pivot = frame.pivot_table(index=index_columns, columns="quantile", values="y_pred", aggfunc="mean")
    truth = frame.groupby(index_columns, dropna=False, sort=True)["y"].first()
    aligned = pivot.join(truth.rename("y"), how="inner")
    for lower_q, upper_q in interval_pairs:
        if lower_q >= upper_q:
            raise ValueError(f"Interval lower quantile must be below upper quantile, got {(lower_q, upper_q)!r}.")
        lower_column = _matching_quantile_column(aligned.columns, lower_q)
        upper_column = _matching_quantile_column(aligned.columns, upper_q)
        if lower_column is None or upper_column is None:
            continue
        pair = aligned.loc[:, [lower_column, upper_column, "y"]].dropna().copy()
        label = f"{lower_q:.2f}_{upper_q:.2f}"
        if pair.empty:
            payload[f"coverage_{label}"] = np.nan
            payload[f"mean_interval_width_{label}"] = np.nan
            payload[f"winkler_score_{label}"] = np.nan
            continue
        lower = np.minimum(pair[lower_column].astype(float), pair[upper_column].astype(float))
        upper = np.maximum(pair[lower_column].astype(float), pair[upper_column].astype(float))
        y = pair["y"].astype(float)
        width = upper - lower
        alpha = float(lower_q + (1.0 - upper_q))
        below = y < lower
        above = y > upper
        winkler = width.copy()
        winkler[below] = winkler[below] + (2.0 / alpha) * (lower[below] - y[below])
        winkler[above] = winkler[above] + (2.0 / alpha) * (y[above] - upper[above])
        payload[f"coverage_{label}"] = float(((y >= lower) & (y <= upper)).mean())
        payload[f"mean_interval_width_{label}"] = float(width.mean())
        payload[f"winkler_score_{label}"] = float(winkler.mean())
    return payload


def _normalise_quantile_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = _normalise_prediction_grid(predictions)
    frame["quantile"] = frame["quantile"].astype(float)
    return frame


def _normalise_prediction_grid(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    for column in ["origin_ds", "target_ds", "ds"]:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=False)
    if "target_ds" in frame.columns:
        frame["ds"] = frame["target_ds"]
    elif "ds" in frame.columns:
        frame["target_ds"] = frame["ds"]
    else:
        frame["ds"] = pd.NaT
        frame["target_ds"] = pd.NaT
    if "origin_ds" not in frame.columns:
        frame["origin_ds"] = pd.NaT
    if "origin_y" not in frame.columns:
        frame["origin_y"] = np.nan
    return frame


def _normalise_quantiles(quantiles: Iterable[float]) -> list[float]:
    values = sorted({float(value) for value in quantiles})
    invalid = [value for value in values if value <= 0.0 or value >= 1.0]
    if invalid:
        raise ValueError(f"Quantiles must be within (0, 1): {invalid}")
    if not values:
        raise ValueError("At least one quantile is required.")
    return values


def _matching_quantile_column(columns: pd.Index, target: float) -> float | None:
    for column in columns:
        if isinstance(column, (float, int)) and np.isclose(float(column), float(target)):
            return float(column)
    return None


def _empty_quantile_prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "origin_ds",
            "target_ds",
            "ds",
            "horizon",
            "origin_y",
            "y",
            "quantile",
            "y_pred",
            "model",
            "model_family",
            "feature_set",
            "target_mode",
            "split",
            "seed",
        ]
    )
