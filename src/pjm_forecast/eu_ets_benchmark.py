from __future__ import annotations

from math import pi, sqrt

import numpy as np
import pandas as pd


EUA_OPTIONAL_SIGNAL_COLUMNS = (
    "auction_volume_tco2",
    "auction_event_count",
    "total_amount_of_bids_tco2",
    "number_of_bids",
    "number_of_successful_bids",
    "minimum_bid_eur_tco2",
    "maximum_bid_eur_tco2",
    "mean_bid_eur_tco2",
    "median_bid_eur_tco2",
    "bid_cover_ratio",
)


def build_daily_eua_features(
    daily: pd.DataFrame,
    *,
    lags: tuple[int, ...] = (1, 5, 20),
    rolling_windows: tuple[int, ...] = (5, 20),
) -> pd.DataFrame:
    required = ["ds", "y"]
    missing = [column for column in required if column not in daily.columns]
    if missing:
        raise ValueError(f"Daily EUA frame is missing required columns: {missing}")

    optional_columns = [column for column in EUA_OPTIONAL_SIGNAL_COLUMNS if column in daily.columns]
    frame = daily.loc[:, [*required, *optional_columns]].copy()
    frame["ds"] = pd.to_datetime(frame["ds"], utc=False).dt.normalize()
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    for column in optional_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[required].isna().any().any():
        missing_counts = frame[required].isna().sum()
        raise ValueError(f"Daily EUA frame contains missing values: {missing_counts.to_dict()}")
    if frame["ds"].duplicated().any():
        duplicates = frame.loc[frame["ds"].duplicated(), "ds"].dt.date.unique().tolist()
        raise ValueError(f"Daily EUA frame contains duplicate ds values: {duplicates[:5]}")

    frame = frame.sort_values("ds").reset_index(drop=True)
    shifted_y = frame["y"].shift(1)
    frame["day_of_week"] = frame["ds"].dt.dayofweek
    frame["month"] = frame["ds"].dt.month
    frame["day_of_week_sin"] = np.sin(2.0 * pi * frame["day_of_week"] / 7.0)
    frame["day_of_week_cos"] = np.cos(2.0 * pi * frame["day_of_week"] / 7.0)
    frame["month_sin"] = np.sin(2.0 * pi * frame["month"] / 12.0)
    frame["month_cos"] = np.cos(2.0 * pi * frame["month"] / 12.0)
    for lag in lags:
        if lag <= 0:
            raise ValueError(f"EUA lag values must be positive: {lag}")
        frame[f"y_lag_{lag}"] = frame["y"].shift(lag)
    for window in rolling_windows:
        if window <= 0:
            raise ValueError(f"EUA rolling windows must be positive: {window}")
        frame[f"y_roll_mean_{window}"] = shifted_y.rolling(window=window, min_periods=window).mean()
        frame[f"y_roll_std_{window}"] = shifted_y.rolling(window=window, min_periods=window).std().fillna(0.0)
    for column in optional_columns:
        frame[f"{column}_lag_1"] = frame[column].shift(1)
        shifted_signal = frame[column].shift(1)
        for window in rolling_windows:
            frame[f"{column}_roll_mean_{window}"] = shifted_signal.rolling(window=window, min_periods=window).mean()
    return frame


def run_daily_eua_baselines(
    daily: pd.DataFrame,
    *,
    split_date: pd.Timestamp,
    lags: tuple[int, ...] = (1, 5, 20),
    rolling_windows: tuple[int, ...] = (5, 20),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = build_daily_eua_features(daily, lags=lags, rolling_windows=rolling_windows)
    split = pd.Timestamp(split_date).normalize()
    evaluation = features[features["ds"] >= split].copy()
    if evaluation.empty:
        raise ValueError(f"No EUA rows are available on or after split_date={split.date()}.")

    prediction_frames = []
    model_columns = {f"lag_{lag}": f"y_lag_{lag}" for lag in lags}
    model_columns.update({f"rolling_mean_{window}": f"y_roll_mean_{window}" for window in rolling_windows})
    for model_name, prediction_column in model_columns.items():
        model_eval = evaluation.loc[:, ["ds", "y", prediction_column]].dropna().copy()
        if model_eval.empty:
            continue
        model_eval = model_eval.rename(columns={prediction_column: "y_pred"})
        model_eval["model"] = model_name
        prediction_frames.append(model_eval.loc[:, ["ds", "y", "y_pred", "model"]])

    if not prediction_frames:
        raise ValueError("No baseline predictions could be generated for the requested split.")

    predictions = pd.concat(prediction_frames, axis=0, ignore_index=True).sort_values(["model", "ds"]).reset_index(drop=True)
    metrics = _baseline_metrics(predictions)
    return predictions, metrics


def run_daily_eua_ridge_benchmark(
    daily: pd.DataFrame,
    *,
    split_date: pd.Timestamp,
    train_window_rows: int = 500,
    min_train_rows: int = 200,
    lags: tuple[int, ...] = (1, 5, 20),
    rolling_windows: tuple[int, ...] = (5, 20),
    include_optional_signals: bool = False,
    model_name: str = "ridge_lag_roll",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if train_window_rows <= 0:
        raise ValueError("train_window_rows must be positive.")
    if min_train_rows <= 0:
        raise ValueError("min_train_rows must be positive.")
    if min_train_rows > train_window_rows:
        raise ValueError("min_train_rows must be less than or equal to train_window_rows.")

    try:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("run_daily_eua_ridge_benchmark requires scikit-learn.") from exc

    features = build_daily_eua_features(daily, lags=lags, rolling_windows=rolling_windows)
    feature_columns = _ridge_feature_columns(
        features,
        lags=lags,
        rolling_windows=rolling_windows,
        include_optional_signals=include_optional_signals,
    )
    model_frame = features.dropna(subset=["y", *feature_columns]).reset_index(drop=True)
    split = pd.Timestamp(split_date).normalize()
    prediction_rows = []

    for row_index, row in model_frame.iterrows():
        forecast_day = pd.Timestamp(row["ds"])
        if forecast_day < split:
            continue

        train_frame = model_frame.iloc[:row_index].tail(train_window_rows)
        if len(train_frame) < min_train_rows:
            continue

        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(train_frame.loc[:, feature_columns], train_frame["y"].astype(float))
        y_pred = float(model.predict(row.loc[feature_columns].to_frame().T)[0])
        prediction_rows.append(
            {
                "ds": forecast_day,
                "y": float(row["y"]),
                "y_pred": y_pred,
                "model": model_name,
                "train_rows": int(len(train_frame)),
                "train_end": pd.Timestamp(train_frame["ds"].iloc[-1]),
            }
        )

    if not prediction_rows:
        raise ValueError("No Ridge predictions could be generated for the requested split and train window.")

    predictions = pd.DataFrame(prediction_rows)
    metrics = _baseline_metrics(predictions)
    return predictions, metrics


def _baseline_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, model_df in predictions.groupby("model", sort=True):
        errors = model_df["y_pred"].astype(float) - model_df["y"].astype(float)
        actual_direction = model_df["y"].astype(float).diff()
        predicted_direction = model_df["y_pred"].astype(float).diff()
        direction_mask = actual_direction.ne(0.0) & predicted_direction.notna()
        direction_accuracy = np.nan
        if direction_mask.any():
            direction_accuracy = float((np.sign(actual_direction[direction_mask]) == np.sign(predicted_direction[direction_mask])).mean())
        rows.append(
            {
                "model": model_name,
                "rows": int(len(model_df)),
                "mae": float(errors.abs().mean()),
                "rmse": float(sqrt((errors**2).mean())),
                "direction_accuracy": direction_accuracy,
            }
        )
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def _ridge_feature_columns(
    features: pd.DataFrame,
    *,
    lags: tuple[int, ...],
    rolling_windows: tuple[int, ...],
    include_optional_signals: bool = False,
) -> list[str]:
    columns = [
        *[f"y_lag_{lag}" for lag in lags],
        *[f"y_roll_mean_{window}" for window in rolling_windows],
        *[f"y_roll_std_{window}" for window in rolling_windows],
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
    ]
    if not include_optional_signals:
        return columns

    for source_column in EUA_OPTIONAL_SIGNAL_COLUMNS:
        lag_column = f"{source_column}_lag_1"
        if lag_column in features.columns:
            columns.append(lag_column)
        for window in rolling_windows:
            rolling_column = f"{source_column}_roll_mean_{window}"
            if rolling_column in features.columns:
                columns.append(rolling_column)
    return columns
