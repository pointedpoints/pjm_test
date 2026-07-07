from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.eu_ets_secondary_preprocessing import (
    CALENDAR_COLUMNS,
    FUTR_EXOG_COLUMNS,
    HIST_EXOG_COLUMNS,
    PRICE_HISTORY_COLUMNS,
    SECONDARY_MARKET_COLUMNS,
)
from pjm_forecast.eu_ets_forecast_protocol import (
    horizon_safe_training_frame,
    restore_price_prediction,
    target_column_for_horizon,
    target_ds_for_horizon,
    target_values,
)
from pjm_forecast.eu_ets_wavelet_features import WAVELET_FEATURE_COLUMNS, add_rolling_wavelet_features


SUPERVISED_INPUT = Path("data/processed/eu_ets/eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv")
POWER_INPUT = Path(
    "data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv"
)
OUTPUT_DIR = Path("artifacts_experiments/eu_ets_tree_power_baselines")
PRICE_ONLY_FEATURES = [*PRICE_HISTORY_COLUMNS, *CALENDAR_COLUMNS]
OHLCV_FEATURES = [*PRICE_ONLY_FEATURES, *SECONDARY_MARKET_COLUMNS]
AUCTION_REALIZED_FEATURES = [*PRICE_ONLY_FEATURES, *HIST_EXOG_COLUMNS]
AUCTION_SCHEDULE_FEATURES = [
    *AUCTION_REALIZED_FEATURES,
    *[column for column in FUTR_EXOG_COLUMNS if column not in CALENDAR_COLUMNS],
]
AUCTION_OHLCV_FEATURES = [
    *OHLCV_FEATURES,
    *HIST_EXOG_COLUMNS,
    *[column for column in FUTR_EXOG_COLUMNS if column not in CALENDAR_COLUMNS],
]
DEFAULT_SELECTION_JSONS = {
    "price_top30": Path("data/processed/eu_ets/power_feature_selection_train_only_top30.json"),
    "combined_top30": Path("data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_top30.json"),
    "fundamental_top30": Path(
        "data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_fundamental_top30.json"
    ),
    "balanced_price15_fund30": Path(
        "data/processed/eu_ets/power_fundamentals_core_trimmed_feature_selection_train_only_balanced_price15_fund30.json"
    ),
    "combined_top60": Path("data/processed/eu_ets/power_fundamentals_core_feature_selection_train_only_top60.json"),
    "power_top30": Path("data/processed/eu_ets/power_feature_selection_train_only_top30.json"),
}
SELECTION_BACKED_FEATURE_SETS = set(DEFAULT_SELECTION_JSONS)
WAVELET_BASE_FEATURE_SETS = {
    "auction_ohlcv_wavelet": "auction_ohlcv",
    "combined_top30_wavelet": "combined_top30",
}
WAVELET_FEATURE_SETS = set(WAVELET_BASE_FEATURE_SETS)


def base_feature_set(feature_set: str) -> str:
    return WAVELET_BASE_FEATURE_SETS.get(feature_set, feature_set)


def is_wavelet_feature_set(feature_set: str) -> bool:
    return feature_set in WAVELET_FEATURE_SETS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rolling XGBoost/LightGBM baselines for EUA secondary prices.")
    parser.add_argument("--supervised-input", type=Path, default=SUPERVISED_INPUT)
    parser.add_argument("--power-input", type=Path, default=POWER_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-window-rows", type=int, default=600)
    parser.add_argument("--min-train-rows", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="*", default=[7])
    parser.add_argument("--models", nargs="*", default=["xgboost", "lightgbm"])
    parser.add_argument("--feature-sets", nargs="*", default=["auction", "price_top30", "combined_top30"])
    parser.add_argument("--target-modes", nargs="*", default=["level"], choices=["level", "direct_delta", "log_return"])
    parser.add_argument("--horizons", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    parser.add_argument("--splits", nargs="*", default=["validation", "test"])
    parser.add_argument(
        "--selection-jsons",
        nargs="*",
        default=[],
        help="Optional NAME=PATH overrides for selection-backed feature sets.",
    )
    return parser.parse_args()


def parse_selection_json_overrides(values: list[str]) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Selection JSON override must use NAME=PATH format: {value!r}")
        name, path = value.split("=", maxsplit=1)
        if not name or not path:
            raise ValueError(f"Selection JSON override must use NAME=PATH format: {value!r}")
        overrides[name] = Path(path)
    return overrides


def load_power_selection(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    usage = payload.get("recommended_usage", {})
    selected = usage.get("hist_exog_add", payload.get("selected_features", []))
    if not isinstance(selected, list) or not all(isinstance(column, str) for column in selected):
        raise ValueError(f"Invalid power selection JSON format: {path}")
    return selected


def selection_paths_for_feature_sets(feature_sets: list[str], overrides: dict[str, Path]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for feature_set in feature_sets:
        base_set = base_feature_set(feature_set)
        if base_set in {"auction", "price_only", "ohlcv", "auction_ohlcv"}:
            continue
        path = overrides.get(feature_set, overrides.get(base_set, DEFAULT_SELECTION_JSONS.get(base_set)))
        if path is None:
            raise ValueError(f"No selection JSON is configured for feature_set={feature_set!r}.")
        paths[feature_set] = path
    return paths


def load_selected_features_by_set(feature_sets: list[str], overrides: dict[str, Path]) -> dict[str, list[str]]:
    selected: dict[str, list[str]] = {}
    for feature_set, path in selection_paths_for_feature_sets(feature_sets, overrides).items():
        if not path.exists():
            raise FileNotFoundError(f"Selection JSON not found for feature_set={feature_set!r}: {path}")
        selected[feature_set] = load_power_selection(path)
    return selected


def load_frame(args: argparse.Namespace, selected_features_by_set: dict[str, list[str]]) -> pd.DataFrame:
    supervised = pd.read_csv(args.supervised_input, parse_dates=["ds"])
    if selected_features_by_set:
        power = pd.read_csv(args.power_input, parse_dates=["ds"])
        selected_features = sorted({column for columns in selected_features_by_set.values() for column in columns})
        missing = [column for column in selected_features if column not in power.columns and column not in supervised.columns]
        if missing:
            raise ValueError(f"Selected power columns missing from power input: {missing}")
        merge_columns = ["ds", *[column for column in selected_features if column in power.columns and column not in supervised.columns]]
        if len(merge_columns) > 1:
            supervised = supervised.merge(power.loc[:, merge_columns], on="ds", how="inner")
    if any(is_wavelet_feature_set(feature_set) for feature_set in getattr(args, "feature_sets", [])):
        supervised = add_rolling_wavelet_features(supervised)
    return supervised.sort_values("ds").reset_index(drop=True)


def feature_columns(feature_set: str, selected_power: list[str]) -> list[str]:
    base_set = base_feature_set(feature_set)
    if base_set == "price_only":
        features = list(PRICE_ONLY_FEATURES)
    elif base_set == "ohlcv":
        features = list(OHLCV_FEATURES)
    elif base_set == "auction":
        features = list(AUCTION_SCHEDULE_FEATURES)
    elif base_set == "auction_ohlcv":
        features = list(AUCTION_OHLCV_FEATURES)
    elif base_set in SELECTION_BACKED_FEATURE_SETS:
        features = list(dict.fromkeys([*AUCTION_SCHEDULE_FEATURES, *selected_power]))
    else:
        raise ValueError(f"Unknown feature_set={feature_set!r}")
    if is_wavelet_feature_set(feature_set):
        features = list(dict.fromkeys([*features, *WAVELET_FEATURE_COLUMNS]))
    return features


def estimator(model_family: str, seed: int):
    if model_family == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    if model_family == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Unknown model_family={model_family!r}")


def numeric_frame(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = frame.loc[:, columns].copy()
    for column in out.columns:
        out[column] = pd.to_numeric(out[column], errors="raise")
    return out


def evaluate_one(
    frame: pd.DataFrame,
    *,
    split: str,
    model_family: str,
    feature_set: str,
    features: list[str],
    seed: int,
    train_window_rows: int,
    min_train_rows: int,
    target_mode: str = "level",
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> pd.DataFrame:
    missing_features = [column for column in features if column not in frame.columns]
    if missing_features:
        raise ValueError(f"Feature columns missing from frame for {feature_set}: {missing_features}")

    rows: list[dict[str, object]] = []
    split_rows = frame[frame["split"] == split]
    model_name = f"{model_family}_{feature_set}_{target_mode}_window{train_window_rows}_seed{seed}"

    for row_index, row in split_rows.iterrows():
        if row[features].isna().any():
            continue
        x_future = numeric_frame(row.to_frame().T, features)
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
            train_ready = train_frame.dropna(subset=[target_column, *features])
            if len(train_ready) < min_train_rows:
                continue
            model = estimator(model_family, seed)
            model.fit(numeric_frame(train_ready, features), target_values(train_ready, target_column, target_mode))
            raw_pred = float(model.predict(x_future)[0])
            y_pred = restore_price_prediction(float(row["y"]), raw_pred, target_mode)
            target_ds = target_ds_for_horizon(frame, origin_index=int(row_index), horizon=int(horizon))
            rows.append(
                {
                    "origin_ds": row["ds"],
                    "target_ds": target_ds,
                    "ds": target_ds,
                    "horizon": horizon,
                    "origin_y": float(row["y"]),
                    "y": float(row[target_column]),
                    "y_pred": y_pred,
                    "model": model_name,
                    "model_family": model_family,
                    "feature_set": feature_set,
                    "target_mode": target_mode,
                    "prediction_space": target_mode,
                    "raw_prediction": raw_pred,
                    "split": split,
                    "seed": seed,
                    "train_window_rows": train_window_rows,
                    "train_start": train_ready["ds"].iloc[0],
                    "train_end": train_ready["ds"].iloc[-1],
                    "train_rows": int(len(train_ready)),
                    "n_features": len(features),
                }
            )
    return pd.DataFrame(rows)


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_cols = ["split", "model", "model_family", "feature_set", "target_mode", "seed", "train_window_rows"]
    for keys, group in predictions.groupby(group_cols, sort=True):
        split, model, model_family, feature_set, target_mode, seed, train_window_rows = keys
        rows.append(metric_row(group, split, model, model_family, feature_set, target_mode, seed, train_window_rows, "overall"))
        for horizon, horizon_group in group.groupby("horizon", sort=True):
            rows.append(metric_row(horizon_group, split, model, model_family, feature_set, target_mode, seed, train_window_rows, f"h{int(horizon)}"))
    return pd.DataFrame(rows).sort_values(["split", "mae", "model", "horizon"]).reset_index(drop=True)


def metric_row(
    frame: pd.DataFrame,
    split: str,
    model: str,
    model_family: str,
    feature_set: str,
    target_mode: str,
    seed: int,
    train_window_rows: int,
    horizon_label: str,
) -> dict[str, object]:
    errors = frame["y_pred"].astype(float) - frame["y"].astype(float)
    denominator = frame["y_pred"].abs() + frame["y"].abs()
    actual_direction = np.sign(frame["y"].astype(float) - frame["origin_y"].astype(float))
    predicted_direction = np.sign(frame["y_pred"].astype(float) - frame["origin_y"].astype(float))
    direction_mask = actual_direction.ne(0.0)
    return {
        "split": split,
        "model": model,
        "model_family": model_family,
        "feature_set": feature_set,
        "target_mode": target_mode,
        "seed": int(seed),
        "train_window_rows": int(train_window_rows),
        "horizon": horizon_label,
        "rows": int(len(frame)),
        "mae": float(errors.abs().mean()),
        "rmse": float(sqrt(float((errors**2).mean()))),
        "smape": float((2.0 * errors.abs() / denominator.replace(0.0, np.nan)).mean() * 100.0),
        "direction_accuracy": float((actual_direction[direction_mask] == predicted_direction[direction_mask]).mean())
        if direction_mask.any()
        else np.nan,
    }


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
    return {
        "supervised_input": str(args.supervised_input),
        "power_input": str(args.power_input),
        "rows": int(rows),
        "date_min": str(date_min),
        "date_max": str(date_max),
        "train_window_rows": int(args.train_window_rows),
        "min_train_rows": int(args.min_train_rows),
        "target_modes": list(getattr(args, "target_modes", ["level"]) or ["level"]),
        "horizons": [int(horizon) for horizon in (getattr(args, "horizons", [1, 2, 3, 4, 5]) or [1, 2, 3, 4, 5])],
        "selection_jsons": {name: str(path) for name, path in selection_paths.items()},
        "selected_features_by_set": selected_features_by_set,
        "runs": [
            {
                "split": split,
                "seed": int(seed),
                "model_family": model_family,
                "feature_set": feature_set,
                "target_mode": target_mode,
                "train_window_rows": int(args.train_window_rows),
            }
            for split in args.splits
            for seed in args.seeds
            for model_family in args.models
            for feature_set in args.feature_sets
            for target_mode in (list(getattr(args, "target_modes", ["level"]) or ["level"]))
        ],
    }


def plot_overall(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    overall = metrics_df[metrics_df["horizon"] == "overall"].copy()
    for split in sorted(overall["split"].unique()):
        subset = overall[overall["split"] == split].sort_values("mae")
        labels = subset["model_family"] + "_" + subset["feature_set"] + "_w" + subset["train_window_rows"].astype(str)
        fig, ax = plt.subplots(figsize=(10, max(4.5, len(subset) * 0.25)))
        ax.barh(labels, subset["mae"], color="#4C78A8")
        ax.set_title(f"EU ETS Tree Baseline Overall MAE ({split})")
        ax.set_xlabel("MAE")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"tree_baseline_overall_mae_{split}.png", dpi=180)
        plt.close()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    overrides = parse_selection_json_overrides(args.selection_jsons)
    selected_features_by_set = load_selected_features_by_set(args.feature_sets, overrides)
    frame = load_frame(args, selected_features_by_set)
    all_predictions: list[pd.DataFrame] = []
    manifest = build_manifest(
        args,
        rows=len(frame),
        date_min=str(frame["ds"].min().date()),
        date_max=str(frame["ds"].max().date()),
        selected_features_by_set=selected_features_by_set,
    )

    for run in manifest["runs"]:
        feature_set = str(run["feature_set"])
        selected_power = selected_features_by_set.get(feature_set, [])
        features = feature_columns(feature_set, selected_power)
        print(
            "run "
            f"split={run['split']} seed={run['seed']} model={run['model_family']} "
            f"feature_set={feature_set} target_mode={run['target_mode']} "
            f"window={run['train_window_rows']} horizons={manifest['horizons']} n_features={len(features)}"
        )
        preds = evaluate_one(
            frame,
            split=str(run["split"]),
            model_family=str(run["model_family"]),
            feature_set=feature_set,
            features=features,
            seed=int(run["seed"]),
            train_window_rows=int(run["train_window_rows"]),
            min_train_rows=args.min_train_rows,
            target_mode=str(run["target_mode"]),
            horizons=tuple(int(horizon) for horizon in manifest["horizons"]),
        )
        if preds.empty:
            raise ValueError(f"No predictions for run: {run}")
        all_predictions.append(preds)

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
