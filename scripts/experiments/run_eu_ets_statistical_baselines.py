from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
import sys
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.eu_ets_forecast_protocol import (
    horizon_safe_training_frame,
    restore_price_prediction as protocol_restore_price_prediction,
    target_column_for_horizon,
    target_ds_for_horizon,
    target_values as protocol_target_values,
)
from scripts.experiments import run_eu_ets_tree_power_baselines as tree_baselines


SUPERVISED_INPUT = tree_baselines.SUPERVISED_INPUT
POWER_INPUT = tree_baselines.POWER_INPUT
OUTPUT_DIR = Path("artifacts_experiments/eu_ets_statistical_baselines")
UNIVARIATE_FEATURE_SETS = {"univariate", "returns_only"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rolling statistical baselines for EUA secondary prices.")
    parser.add_argument("--supervised-input", type=Path, default=SUPERVISED_INPUT)
    parser.add_argument("--power-input", type=Path, default=POWER_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-window-rows", type=int, default=400)
    parser.add_argument("--min-train-rows", type=int, default=100)
    parser.add_argument("--models", nargs="*", default=["lasso", "arima", "arimax", "garch"])
    parser.add_argument("--feature-sets", nargs="*", default=["univariate", "combined_top30"])
    parser.add_argument("--target-modes", nargs="*", default=["direct_delta"], choices=["level", "direct_delta", "log_return"])
    parser.add_argument("--horizons", type=int, nargs="*", default=[1])
    parser.add_argument("--splits", nargs="*", default=["validation", "test"])
    parser.add_argument("--lasso-alpha", type=float, default=0.01)
    parser.add_argument("--arima-order", type=int, nargs=3, default=[1, 0, 0], metavar=("P", "D", "Q"))
    parser.add_argument("--garch-p", type=int, default=1)
    parser.add_argument("--garch-q", type=int, default=1)
    parser.add_argument(
        "--selection-jsons",
        nargs="*",
        default=[],
        help="Optional NAME=PATH overrides for selection-backed feature sets.",
    )
    return parser.parse_args()


def parse_selection_json_overrides(values: list[str]) -> dict[str, Path]:
    return tree_baselines.parse_selection_json_overrides(values)


def selection_paths_for_feature_sets(feature_sets: list[str], overrides: dict[str, Path]) -> dict[str, Path]:
    tree_feature_sets = [feature_set for feature_set in feature_sets if feature_set not in UNIVARIATE_FEATURE_SETS]
    return tree_baselines.selection_paths_for_feature_sets(tree_feature_sets, overrides)


def load_selected_features_by_set(feature_sets: list[str], overrides: dict[str, Path]) -> dict[str, list[str]]:
    tree_feature_sets = [feature_set for feature_set in feature_sets if feature_set not in UNIVARIATE_FEATURE_SETS]
    return tree_baselines.load_selected_features_by_set(tree_feature_sets, overrides)


def load_frame(args: argparse.Namespace, selected_features_by_set: dict[str, list[str]]) -> pd.DataFrame:
    return tree_baselines.load_frame(args, selected_features_by_set)


def feature_columns(feature_set: str, selected_power: list[str]) -> list[str]:
    if feature_set in UNIVARIATE_FEATURE_SETS:
        return []
    return tree_baselines.feature_columns(feature_set, selected_power)


def numeric_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=frame.index)
    return tree_baselines.numeric_frame(frame, columns)


def target_values(frame: pd.DataFrame, target_column: str, target_mode: str) -> pd.Series:
    return protocol_target_values(frame, target_column, target_mode)


def restore_price_prediction(origin_y: float, raw_prediction: float, target_mode: str) -> float:
    return protocol_restore_price_prediction(origin_y, raw_prediction, target_mode)


def fit_predict_lasso(
    *,
    train_ready: pd.DataFrame,
    x_future: pd.DataFrame,
    features: list[str],
    target_column: str,
    target_mode: str,
    alpha: float,
) -> float:
    if not features:
        raise ValueError("LASSO requires at least one feature column.")
    from sklearn.linear_model import Lasso
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), Lasso(alpha=float(alpha), max_iter=100000))
    model.fit(numeric_frame(train_ready, features), target_values(train_ready, target_column, target_mode))
    return float(model.predict(x_future)[0])


def fit_predict_arimax(
    *,
    train_ready: pd.DataFrame,
    x_future: pd.DataFrame | None,
    features: list[str],
    target_column: str,
    target_mode: str,
    order: tuple[int, int, int],
) -> float:
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
    except ImportError as exc:
        raise ImportError(
            "ARIMA/ARIMAX statistical baselines require statsmodels. "
            "Install it with: python -m pip install statsmodels"
        ) from exc

    y = target_values(train_ready, target_column, target_mode).astype(float).to_numpy()
    exog_train = numeric_frame(train_ready, features).to_numpy(dtype=float) if features else None
    exog_future = x_future.to_numpy(dtype=float) if x_future is not None and features else None
    model = SARIMAX(
        y,
        exog=exog_train,
        order=tuple(int(part) for part in order),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = model.fit(disp=False, maxiter=50, warn_convergence=False)
    forecast = result.forecast(steps=1, exog=exog_future)
    return float(np.asarray(forecast, dtype=float)[0])


def fit_predict_garch(
    *,
    train_ready: pd.DataFrame,
    target_column: str,
    target_mode: str,
    p: int,
    q: int,
) -> tuple[float, float]:
    if target_mode == "level":
        raise ValueError("GARCH baseline should be run on direct_delta or log_return targets, not price levels.")
    try:
        from arch import arch_model
        from arch.utility.exceptions import ConvergenceWarning, DataScaleWarning
    except ImportError as exc:
        raise ImportError(
            "GARCH statistical baselines require the arch package. Install it with: python -m pip install arch"
        ) from exc

    target = target_values(train_ready, target_column, target_mode).astype(float)
    scale = 100.0 if target_mode == "log_return" else 1.0
    series = (target * scale).dropna()
    if len(series) < max(10, p + q + 3):
        raise ValueError("Not enough observations to fit GARCH.")
    model = arch_model(series.to_numpy(dtype=float), mean="AR", lags=1, vol="GARCH", p=int(p), q=int(q), dist="normal")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", DataScaleWarning)
        result = model.fit(disp="off")
    forecast = result.forecast(horizon=1, reindex=False)
    raw_prediction = float(forecast.mean.iloc[-1, 0] / scale)
    variance_forecast = float(forecast.variance.iloc[-1, 0] / (scale**2))
    return raw_prediction, variance_forecast


def evaluate_one(
    frame: pd.DataFrame,
    *,
    split: str,
    model_family: str,
    feature_set: str,
    features: list[str],
    train_window_rows: int,
    min_train_rows: int,
    target_mode: str = "direct_delta",
    horizons: tuple[int, ...] = (1,),
    lasso_alpha: float = 0.001,
    arima_order: tuple[int, int, int] = (1, 0, 0),
    garch_p: int = 1,
    garch_q: int = 1,
) -> pd.DataFrame:
    model_family = model_family.lower()
    missing_features = [column for column in features if column not in frame.columns]
    if missing_features:
        raise ValueError(f"Feature columns missing from frame for {feature_set}: {missing_features}")
    if model_family not in {"lasso", "arima", "arimax", "garch"}:
        raise ValueError(f"Unknown statistical model_family={model_family!r}")

    rows: list[dict[str, object]] = []
    split_rows = frame[frame["split"] == split]
    model_name = f"{model_family}_{feature_set}_{target_mode}_window{train_window_rows}"
    fit_features = features if model_family in {"lasso", "arimax"} else []

    for row_index, row in split_rows.iterrows():
        if fit_features and row[fit_features].isna().any():
            continue
        x_future = numeric_frame(row.to_frame().T, fit_features) if fit_features else None
        for horizon in horizons:
            if horizon < 1:
                raise ValueError(f"Horizons must be positive integers, got {horizon}.")
            target_column = target_column_for_horizon(horizon)
            if target_column not in frame.columns:
                raise ValueError(f"Target column {target_column!r} is missing for horizon {horizon}.")
            train_frame = horizon_safe_training_frame(
                frame,
                origin_index=int(row_index),
                horizon=int(horizon),
                train_window_rows=int(train_window_rows),
            )
            if len(train_frame) < min_train_rows:
                continue
            train_ready = train_frame.dropna(subset=[target_column, *fit_features])
            if len(train_ready) < min_train_rows:
                continue

            variance_forecast = np.nan
            if model_family == "lasso":
                if x_future is None:
                    raise ValueError("LASSO requires future feature values.")
                raw_pred = fit_predict_lasso(
                    train_ready=train_ready,
                    x_future=x_future,
                    features=fit_features,
                    target_column=target_column,
                    target_mode=target_mode,
                    alpha=lasso_alpha,
                )
            elif model_family in {"arima", "arimax"}:
                raw_pred = fit_predict_arimax(
                    train_ready=train_ready,
                    x_future=x_future,
                    features=fit_features,
                    target_column=target_column,
                    target_mode=target_mode,
                    order=arima_order,
                )
            else:
                raw_pred, variance_forecast = fit_predict_garch(
                    train_ready=train_ready,
                    target_column=target_column,
                    target_mode=target_mode,
                    p=garch_p,
                    q=garch_q,
                )

            y_pred = restore_price_prediction(float(row["y"]), raw_pred, target_mode)
            target_ds = target_ds_for_horizon(frame, origin_index=int(row_index), horizon=int(horizon))
            rows.append(
                {
                    "origin_ds": row["ds"],
                    "target_ds": target_ds,
                    "ds": target_ds,
                    "horizon": int(horizon),
                    "origin_y": float(row["y"]),
                    "y": float(row[target_column]),
                    "y_pred": y_pred,
                    "model": model_name,
                    "model_family": model_family,
                    "feature_set": feature_set,
                    "target_mode": target_mode,
                    "prediction_space": target_mode,
                    "raw_prediction": raw_pred,
                    "variance_forecast": variance_forecast,
                    "split": split,
                    "seed": 0,
                    "train_window_rows": train_window_rows,
                    "train_start": train_ready["ds"].iloc[0],
                    "train_end": train_ready["ds"].iloc[-1],
                    "train_rows": int(len(train_ready)),
                    "n_features": len(fit_features),
                    "arima_order": str(tuple(arima_order)) if model_family in {"arima", "arimax"} else "",
                    "garch_p": int(garch_p) if model_family == "garch" else np.nan,
                    "garch_q": int(garch_q) if model_family == "garch" else np.nan,
                }
            )
    return pd.DataFrame(rows)


def metric_row(
    frame: pd.DataFrame,
    split: str,
    model: str,
    model_family: str,
    feature_set: str,
    target_mode: str,
    train_window_rows: int,
    horizon_label: str,
) -> dict[str, object]:
    errors = frame["y_pred"].astype(float) - frame["y"].astype(float)
    denominator = frame["y_pred"].abs() + frame["y"].abs()
    actual_direction = np.sign(frame["y"].astype(float) - frame["origin_y"].astype(float))
    predicted_direction = np.sign(frame["y_pred"].astype(float) - frame["origin_y"].astype(float))
    direction_mask = actual_direction.ne(0.0)
    persistence_errors = frame["origin_y"].astype(float) - frame["y"].astype(float)
    persistence_mae = float(persistence_errors.abs().mean())
    mae = float(errors.abs().mean())
    return {
        "split": split,
        "model": model,
        "model_family": model_family,
        "feature_set": feature_set,
        "target_mode": target_mode,
        "seed": 0,
        "train_window_rows": int(train_window_rows),
        "horizon": horizon_label,
        "rows": int(len(frame)),
        "mae": mae,
        "rmse": float(sqrt(float((errors**2).mean()))),
        "smape": float((2.0 * errors.abs() / denominator.replace(0.0, np.nan)).mean() * 100.0),
        "persistence_mae": persistence_mae,
        "skill_mae_vs_persistence": 1.0 - mae / persistence_mae if persistence_mae > 0.0 else np.nan,
        "direction_accuracy": float((actual_direction[direction_mask] == predicted_direction[direction_mask]).mean())
        if direction_mask.any()
        else np.nan,
    }


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_cols = ["split", "model", "model_family", "feature_set", "target_mode", "train_window_rows"]
    for keys, group in predictions.groupby(group_cols, sort=True):
        split, model, model_family, feature_set, target_mode, train_window_rows = keys
        rows.append(metric_row(group, split, model, model_family, feature_set, target_mode, train_window_rows, "overall"))
        for horizon, horizon_group in group.groupby("horizon", sort=True):
            rows.append(
                metric_row(horizon_group, split, model, model_family, feature_set, target_mode, train_window_rows, f"h{int(horizon)}")
            )
    return pd.DataFrame(rows).sort_values(["split", "mae", "model", "horizon"]).reset_index(drop=True)


def build_manifest(
    args: argparse.Namespace,
    *,
    rows: int,
    date_min: str,
    date_max: str,
    selected_features_by_set: dict[str, list[str]],
) -> dict[str, Any]:
    overrides = parse_selection_json_overrides(list(getattr(args, "selection_jsons", []) or []))
    selection_paths = selection_paths_for_feature_sets(list(args.feature_sets), overrides)
    target_modes = list(getattr(args, "target_modes", ["direct_delta"]) or ["direct_delta"])
    return {
        "supervised_input": str(args.supervised_input),
        "power_input": str(args.power_input),
        "rows": int(rows),
        "date_min": str(date_min),
        "date_max": str(date_max),
        "train_window_rows": int(args.train_window_rows),
        "min_train_rows": int(args.min_train_rows),
        "target_modes": target_modes,
        "horizons": [int(horizon) for horizon in (getattr(args, "horizons", [1]) or [1])],
        "selection_jsons": {name: str(path) for name, path in selection_paths.items()},
        "selected_features_by_set": selected_features_by_set,
        "statistical_config": {
            "lasso_alpha": float(args.lasso_alpha),
            "arima_order": [int(part) for part in args.arima_order],
            "garch": {"p": int(args.garch_p), "q": int(args.garch_q)},
        },
        "runs": [
            {
                "split": split,
                "model_family": model_family,
                "feature_set": feature_set,
                "target_mode": target_mode,
                "train_window_rows": int(args.train_window_rows),
            }
            for split in args.splits
            for model_family in args.models
            for feature_set in args.feature_sets
            for target_mode in target_modes
        ],
    }


def plot_overall(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    overall = metrics_df[metrics_df["horizon"] == "overall"].copy()
    for split in sorted(overall["split"].unique()):
        subset = overall[overall["split"] == split].sort_values("mae")
        labels = subset["model_family"] + "_" + subset["feature_set"] + "_" + subset["target_mode"]
        fig, ax = plt.subplots(figsize=(10, max(4.5, len(subset) * 0.25)))
        ax.barh(labels, subset["mae"], color="#6B7280")
        ax.set_title(f"EU ETS Statistical Baseline Overall MAE ({split})")
        ax.set_xlabel("MAE")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"statistical_baseline_overall_mae_{split}.png", dpi=180)
        plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    overrides = parse_selection_json_overrides(args.selection_jsons)
    selected_features_by_set = load_selected_features_by_set(args.feature_sets, overrides)
    frame = load_frame(args, selected_features_by_set)
    manifest = build_manifest(
        args,
        rows=len(frame),
        date_min=str(frame["ds"].min().date()),
        date_max=str(frame["ds"].max().date()),
        selected_features_by_set=selected_features_by_set,
    )

    all_predictions: list[pd.DataFrame] = []
    for run in manifest["runs"]:
        feature_set = str(run["feature_set"])
        selected_power = selected_features_by_set.get(feature_set, [])
        features = feature_columns(feature_set, selected_power)
        print(
            "run "
            f"split={run['split']} model={run['model_family']} feature_set={feature_set} "
            f"target_mode={run['target_mode']} window={run['train_window_rows']} "
            f"horizons={manifest['horizons']} n_features={len(features)}"
        )
        predictions = evaluate_one(
            frame,
            split=str(run["split"]),
            model_family=str(run["model_family"]),
            feature_set=feature_set,
            features=features,
            train_window_rows=int(run["train_window_rows"]),
            min_train_rows=int(args.min_train_rows),
            target_mode=str(run["target_mode"]),
            horizons=tuple(int(horizon) for horizon in manifest["horizons"]),
            lasso_alpha=float(args.lasso_alpha),
            arima_order=tuple(int(part) for part in args.arima_order),
            garch_p=int(args.garch_p),
            garch_q=int(args.garch_q),
        )
        if predictions.empty:
            raise ValueError(f"No predictions for run: {run}")
        all_predictions.append(predictions)

    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics_df = metrics(predictions)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    metrics_df.to_csv(args.output_dir / "metrics.csv", index=False)
    overall = metrics_df[metrics_df["horizon"] == "overall"].copy().sort_values(["split", "mae"])
    overall.to_csv(args.output_dir / "overall_metrics.csv", index=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_overall(metrics_df, args.output_dir)
    print(overall.to_string(index=False))
    print(f"written {args.output_dir}")


if __name__ == "__main__":
    main()
