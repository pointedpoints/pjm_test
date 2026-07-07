from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from pjm_forecast.eu_ets_forecast_protocol import (
    horizon_safe_training_frame,
    target_column_for_horizon,
    target_ds_for_horizon,
)
from pjm_forecast.eu_ets_secondary_preprocessing import CALENDAR_COLUMNS, FUTR_EXOG_COLUMNS, HIST_EXOG_COLUMNS, PRICE_HISTORY_COLUMNS


PRICE_ONLY_FEATURES = [*PRICE_HISTORY_COLUMNS, *CALENDAR_COLUMNS]
AUCTION_REALIZED_FEATURES = [*PRICE_ONLY_FEATURES, *HIST_EXOG_COLUMNS]
AUCTION_SCHEDULE_FEATURES = [*AUCTION_REALIZED_FEATURES, *[column for column in FUTR_EXOG_COLUMNS if column not in CALENDAR_COLUMNS]]

DEFAULT_MODELS = (
    "random_walk",
    "moving_average_5",
    "moving_average_20",
    "ridge_price_only",
    "ridge_price_auction_realized",
    "ridge_price_auction_schedule",
    "xgboost_price_only",
    "xgboost_price_auction",
)


def tune_secondary_baseline_params(
    supervised: pd.DataFrame,
    *,
    train_window_rows: int = 600,
    min_train_rows: int = 500,
    ridge_alphas: Iterable[float] = (0.1, 1.0, 10.0),
    xgboost_param_grid: Iterable[dict[str, object]] = (
        {"n_estimators": 50, "max_depth": 2, "learning_rate": 0.05},
        {"n_estimators": 80, "max_depth": 2, "learning_rate": 0.03},
    ),
) -> dict[str, object]:
    ridge_scores = []
    for alpha in ridge_alphas:
        _, metrics = evaluate_secondary_baselines(
            supervised,
            models=("ridge_price_only",),
            split="validation",
            train_window_rows=train_window_rows,
            min_train_rows=min_train_rows,
            ridge_alpha=float(alpha),
        )
        score = _overall_mae(metrics, "ridge_price_only")
        ridge_scores.append((score, float(alpha)))
    best_ridge = min(ridge_scores, key=lambda item: item[0])

    xgboost_scores = []
    for params in xgboost_param_grid:
        _, metrics = evaluate_secondary_baselines(
            supervised,
            models=("xgboost_price_only",),
            split="validation",
            train_window_rows=train_window_rows,
            min_train_rows=min_train_rows,
            xgboost_params=params,
        )
        xgboost_scores.append((_overall_mae(metrics, "xgboost_price_only"), dict(params)))

    result: dict[str, object] = {
        "ridge_alpha": best_ridge[1],
        "ridge_validation_mae": best_ridge[0],
        "selection_metric": "overall_mae",
        "validation_rows": int((supervised["split"] == "validation").sum()),
    }
    if xgboost_scores:
        best_xgboost = min(xgboost_scores, key=lambda item: item[0])
        result["xgboost_params"] = best_xgboost[1]
        result["xgboost_validation_mae"] = best_xgboost[0]
    return result


def evaluate_secondary_baselines(
    supervised: pd.DataFrame,
    *,
    models: Iterable[str] = DEFAULT_MODELS,
    split: str = "test",
    train_window_rows: int = 600,
    min_train_rows: int = 500,
    ridge_alpha: float = 1.0,
    xgboost_params: dict[str, object] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = supervised.copy()
    frame["ds"] = pd.to_datetime(frame["ds"], utc=False).dt.normalize()
    frame = frame.sort_values("ds").reset_index(drop=True)

    prediction_frames = []
    for model_name in models:
        if model_name == "random_walk":
            prediction_frames.append(_evaluate_naive(frame, model_name=model_name, source_column="y", split=split, train_window_rows=train_window_rows, min_train_rows=min_train_rows))
        elif model_name == "moving_average_5":
            prediction_frames.append(_evaluate_naive(frame, model_name=model_name, source_column="y_roll5_mean_lag1", split=split, train_window_rows=train_window_rows, min_train_rows=min_train_rows))
        elif model_name == "moving_average_20":
            prediction_frames.append(_evaluate_naive(frame, model_name=model_name, source_column="y_roll20_mean_lag1", split=split, train_window_rows=train_window_rows, min_train_rows=min_train_rows))
        elif model_name.startswith("ridge_"):
            prediction_frames.append(
                _evaluate_sklearn_model(
                    frame,
                    model_name=model_name,
                    feature_columns=_features_for_model(model_name),
                    split=split,
                    train_window_rows=train_window_rows,
                    min_train_rows=min_train_rows,
                    estimator_factory=lambda: _ridge_pipeline(alpha=ridge_alpha),
                )
            )
        elif model_name.startswith("xgboost_"):
            prediction_frames.append(
                _evaluate_sklearn_model(
                    frame,
                    model_name=model_name,
                    feature_columns=_features_for_model(model_name),
                    split=split,
                    train_window_rows=train_window_rows,
                    min_train_rows=min_train_rows,
                    estimator_factory=lambda: _xgboost_regressor(xgboost_params),
                )
            )
        else:
            raise ValueError(f"Unknown EUA secondary baseline model: {model_name}")

    predictions = pd.concat([part for part in prediction_frames if not part.empty], ignore_index=True)
    if predictions.empty:
        raise ValueError("No EUA secondary baseline predictions were generated.")
    metrics = _metrics(predictions)
    return predictions.sort_values(["model", "ds", "horizon"]).reset_index(drop=True), metrics


def write_secondary_baseline_outputs(predictions: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path | str) -> dict[str, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": output_path / "predictions.csv",
        "metrics": output_path / "metrics.csv",
        "comparison_plot": output_path / "model_comparison.png",
    }
    predictions.to_csv(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    _plot_overall_mae(metrics, paths["comparison_plot"])
    return paths


def _evaluate_naive(
    frame: pd.DataFrame,
    *,
    model_name: str,
    source_column: str,
    split: str,
    train_window_rows: int,
    min_train_rows: int,
) -> pd.DataFrame:
    rows = []
    for row_index, row in frame[frame["split"] == split].iterrows():
        train_frame = frame.iloc[:row_index].tail(train_window_rows)
        if len(train_frame) < min_train_rows:
            continue
        y_pred = float(row[source_column])
        for horizon in range(1, 6):
            rows.append(_prediction_row(frame, row_index, row, horizon, y_pred, model_name, split, train_frame))
    return pd.DataFrame(rows)


def _evaluate_sklearn_model(
    frame: pd.DataFrame,
    *,
    model_name: str,
    feature_columns: list[str],
    split: str,
    train_window_rows: int,
    min_train_rows: int,
    estimator_factory,
) -> pd.DataFrame:
    rows = []
    for row_index, row in frame[frame["split"] == split].iterrows():
        for horizon in range(1, 6):
            target_column = target_column_for_horizon(horizon)
            train_frame = horizon_safe_training_frame(
                frame,
                origin_index=int(row_index),
                horizon=int(horizon),
                train_window_rows=int(train_window_rows),
            )
            if len(train_frame) < min_train_rows:
                continue
            train_ready = train_frame.dropna(subset=[target_column, *feature_columns])
            if len(train_ready) < min_train_rows:
                continue
            estimator = estimator_factory()
            x_train = _numeric_feature_frame(train_ready.loc[:, feature_columns])
            x_future = _numeric_feature_frame(row.loc[feature_columns].to_frame().T)
            estimator.fit(x_train, train_ready[target_column].astype(float))
            y_pred = float(estimator.predict(x_future)[0])
            rows.append(_prediction_row(frame, row_index, row, horizon, y_pred, model_name, split, train_ready))
    return pd.DataFrame(rows)


def _prediction_row(
    frame: pd.DataFrame,
    row_index: int,
    row: pd.Series,
    horizon: int,
    y_pred: float,
    model_name: str,
    split: str,
    train_frame: pd.DataFrame,
) -> dict[str, object]:
    target_ds = target_ds_for_horizon(frame, origin_index=int(row_index), horizon=int(horizon))
    return {
        "ds": row["ds"],
        "target_ds": target_ds,
        "horizon": horizon,
        "origin_y": float(row["y"]),
        "y": float(row[f"y_h{horizon}"]),
        "y_pred": y_pred,
        "model": model_name,
        "split": split,
        "train_start": train_frame["ds"].iloc[0],
        "train_end": train_frame["ds"].iloc[-1],
        "train_rows": int(len(train_frame)),
    }


def _features_for_model(model_name: str) -> list[str]:
    if model_name.endswith("price_only"):
        return PRICE_ONLY_FEATURES
    if model_name == "ridge_price_auction_realized":
        return AUCTION_REALIZED_FEATURES
    if model_name in {"ridge_price_auction_schedule", "xgboost_price_auction"}:
        return AUCTION_SCHEDULE_FEATURES
    raise ValueError(f"No feature set is defined for model: {model_name}")


def _ridge_pipeline(*, alpha: float):
    try:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("Ridge baselines require scikit-learn.") from exc
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _xgboost_regressor(params: dict[str, object] | None):
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError("XGBoost baseline requires installing the ml extras: python -m pip install -e .[dev,ml]") from exc

    defaults: dict[str, object] = {
        "n_estimators": 80,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "reg:squarederror",
        "random_state": 0,
        "n_jobs": 1,
    }
    if params:
        defaults.update(params)
    return XGBRegressor(**defaults)


def _numeric_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    converted = frame.copy()
    for column in converted.columns:
        converted[column] = pd.to_numeric(converted[column], errors="raise")
    return converted


def _metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, model_df in predictions.groupby("model", sort=True):
        rows.append(_metric_row(model_name, "overall", model_df))
        for horizon, horizon_df in model_df.groupby("horizon", sort=True):
            rows.append(_metric_row(model_name, f"h{int(horizon)}", horizon_df))
    return pd.DataFrame(rows).sort_values(["model", "horizon"]).reset_index(drop=True)


def _metric_row(model_name: str, horizon_label: str, frame: pd.DataFrame) -> dict[str, object]:
    errors = frame["y_pred"].astype(float) - frame["y"].astype(float)
    denominator = frame["y_pred"].abs() + frame["y"].abs()
    smape = np.nan
    if denominator.ne(0.0).any():
        smape = float((2.0 * errors.abs() / denominator.replace(0.0, np.nan)).mean() * 100.0)
    actual_direction = np.sign(frame["y"].astype(float) - frame["origin_y"].astype(float))
    predicted_direction = np.sign(frame["y_pred"].astype(float) - frame["origin_y"].astype(float))
    direction_mask = actual_direction.ne(0.0)
    direction_accuracy = np.nan
    if direction_mask.any():
        direction_accuracy = float((actual_direction[direction_mask] == predicted_direction[direction_mask]).mean())
    return {
        "model": model_name,
        "horizon": horizon_label,
        "rows": int(len(frame)),
        "mae": float(errors.abs().mean()),
        "rmse": float(sqrt(float((errors**2).mean()))),
        "smape": smape,
        "direction_accuracy": direction_accuracy,
    }


def _overall_mae(metrics: pd.DataFrame, model_name: str) -> float:
    row = metrics[(metrics["model"] == model_name) & (metrics["horizon"] == "overall")]
    if row.empty:
        raise ValueError(f"No overall MAE was produced for {model_name}.")
    return float(row["mae"].iloc[0])


def _plot_overall_mae(metrics: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    overall = metrics[metrics["horizon"] == "overall"].sort_values("mae")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(overall["model"], overall["mae"], color="#4267B2")
    ax.set_xlabel("MAE (EUR/tCO2)")
    ax.set_title("EU ETS EUA Secondary Baseline Comparison")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
