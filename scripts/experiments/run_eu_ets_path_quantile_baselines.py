from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.eu_ets_path_quantile import (
    build_path_persistence_quantiles,
    build_residual_calibrated_persistence_quantiles,
    build_rolling_empirical_quantile_predictions,
    quantile_metric_rows,
)
from pjm_forecast.eu_ets_forecast_protocol import (
    horizon_safe_training_frame,
    restore_price_prediction,
    target_column_for_horizon,
    target_ds_for_horizon,
    target_values,
)
from scripts.experiments import run_eu_ets_tree_power_baselines as tree_baselines


SUPERVISED_INPUT = tree_baselines.SUPERVISED_INPUT
POWER_INPUT = tree_baselines.POWER_INPUT
OUTPUT_DIR = Path("artifacts_experiments/eu_ets_path_quantile_baselines")


def realized_horizon_grid(
    frame: pd.DataFrame,
    *,
    splits: list[str],
    horizons: list[int],
    max_origins: int | None = None,
) -> pd.DataFrame:
    data = frame.copy()
    data["ds"] = pd.to_datetime(data["ds"], utc=False)
    split_rows = data.loc[data["split"].astype(str).isin([str(split) for split in splits])]
    if max_origins is not None:
        split_rows = split_rows.head(int(max_origins))

    rows: list[dict[str, object]] = []
    for row_index, row in split_rows.iterrows():
        for horizon in horizons:
            target_column = target_column_for_horizon(int(horizon))
            if target_column not in data.columns or pd.isna(row.get(target_column)):
                continue
            target_ds = target_ds_for_horizon(data, origin_index=int(row_index), horizon=int(horizon))
            if pd.isna(target_ds):
                continue
            rows.append(
                {
                    "origin_ds": row["ds"],
                    "target_ds": target_ds,
                    "ds": target_ds,
                    "horizon": int(horizon),
                    "origin_y": float(row["y"]),
                    "y": float(row[target_column]),
                    "split": row["split"],
                }
            )
    return pd.DataFrame(rows)


def calibration_splits_for_split(split: str) -> list[str]:
    if str(split) == "validation":
        return ["train"]
    if str(split) == "test":
        return ["train", "validation"]
    return ["train"]


def build_residual_calibrated_baseline_for_split(
    frame: pd.DataFrame,
    *,
    split: str,
    quantiles: list[float],
    horizons: list[int],
    max_origins: int | None = None,
) -> pd.DataFrame:
    forecast_grid = realized_horizon_grid(
        frame,
        splits=[str(split)],
        horizons=[int(value) for value in horizons],
        max_origins=max_origins,
    )
    calibration_grid = realized_horizon_grid(
        frame,
        splits=calibration_splits_for_split(str(split)),
        horizons=[int(value) for value in horizons],
    )
    if forecast_grid.empty or calibration_grid.empty:
        return pd.DataFrame()
    return build_residual_calibrated_persistence_quantiles(
        forecast_grid,
        calibration_grid,
        quantiles=quantiles,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EUA 5-day path quantile baselines.")
    parser.add_argument("--supervised-input", type=Path, default=SUPERVISED_INPUT)
    parser.add_argument("--power-input", type=Path, default=POWER_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-window-rows", type=int, default=400)
    parser.add_argument("--min-train-rows", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="*", default=[7])
    parser.add_argument("--models", nargs="*", default=["lightgbm"], choices=["lightgbm", "sklearn_gbrt", "xgboost"])
    parser.add_argument("--feature-sets", nargs="*", default=["auction"])
    parser.add_argument("--target-modes", nargs="*", default=["direct_delta"], choices=["level", "direct_delta", "log_return"])
    parser.add_argument("--quantiles", type=float, nargs="*", default=[0.1, 0.5, 0.9])
    parser.add_argument("--horizons", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    parser.add_argument("--splits", nargs="*", default=["validation", "test"])
    parser.add_argument("--max-origins", type=int, default=None)
    parser.add_argument(
        "--selection-jsons",
        nargs="*",
        default=[],
        help="Optional NAME=PATH overrides for selection-backed feature sets.",
    )
    return parser.parse_args()


def quantile_estimator(model_family: str, seed: int, quantile: float) -> Any:
    model_family = model_family.lower()
    q = float(quantile)
    if model_family == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=int(seed),
            n_jobs=1,
            verbose=-1,
        )
    if model_family == "sklearn_gbrt":
        from sklearn.ensemble import GradientBoostingRegressor

        return GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            random_state=int(seed),
        )
    if model_family == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=int(seed),
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"Unknown quantile model_family={model_family!r}")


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
    target_mode: str = "direct_delta",
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
    horizons: tuple[int, ...] = (1, 2, 3, 4, 5),
    max_origins: int | None = None,
) -> pd.DataFrame:
    missing_features = [column for column in features if column not in frame.columns]
    if missing_features:
        raise ValueError(f"Feature columns missing from frame for {feature_set}: {missing_features}")

    rows: list[dict[str, object]] = []
    split_rows = frame.loc[frame["split"].astype(str).eq(split)]
    if max_origins is not None:
        split_rows = split_rows.head(int(max_origins))
    model_name = f"{model_family}_quantile_{feature_set}_{target_mode}_window{train_window_rows}_seed{seed}"

    for row_index, row in split_rows.iterrows():
        if row[features].isna().any():
            continue
        x_future = tree_baselines.numeric_frame(row.to_frame().T, features)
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
            if len(train_ready) < min_train_rows or pd.isna(row[target_column]):
                continue
            target_ds = target_ds_for_horizon(frame, origin_index=int(row_index), horizon=int(horizon))
            for quantile in quantiles:
                model = quantile_estimator(model_family, int(seed), float(quantile))
                model.fit(
                    tree_baselines.numeric_frame(train_ready, features),
                    target_values(train_ready, target_column, target_mode),
                )
                raw_pred = float(model.predict(x_future)[0])
                rows.append(
                    {
                        "origin_ds": row["ds"],
                        "target_ds": target_ds,
                        "ds": target_ds,
                        "horizon": int(horizon),
                        "origin_y": float(row["y"]),
                        "y": float(row[target_column]),
                        "quantile": float(quantile),
                        "y_pred": restore_price_prediction(float(row["y"]), raw_pred, target_mode),
                        "model": model_name,
                        "model_family": f"{model_family}_quantile",
                        "feature_set": feature_set,
                        "target_mode": target_mode,
                        "prediction_space": target_mode,
                        "raw_prediction": raw_pred,
                        "split": split,
                        "seed": int(seed),
                        "train_window_rows": int(train_window_rows),
                        "train_start": train_ready["ds"].iloc[0],
                        "train_end": train_ready["ds"].iloc[-1],
                        "train_rows": int(len(train_ready)),
                        "n_features": len(features),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["split", "origin_ds", "horizon", "quantile"]).reset_index(drop=True)


def build_manifest(
    args: argparse.Namespace,
    *,
    rows: int,
    date_min: str,
    date_max: str,
    selected_features_by_set: dict[str, list[str]],
) -> dict[str, Any]:
    overrides = tree_baselines.parse_selection_json_overrides(list(getattr(args, "selection_jsons", []) or []))
    selection_paths = tree_baselines.selection_paths_for_feature_sets(list(args.feature_sets), overrides)
    target_modes = [str(value) for value in (getattr(args, "target_modes", ["direct_delta"]) or ["direct_delta"])]
    quantiles = sorted({float(value) for value in getattr(args, "quantiles", [0.1, 0.5, 0.9])})
    horizons = [int(value) for value in (getattr(args, "horizons", [1, 2, 3, 4, 5]) or [1, 2, 3, 4, 5])]
    return {
        "supervised_input": str(args.supervised_input),
        "power_input": str(args.power_input),
        "rows": int(rows),
        "date_min": str(date_min),
        "date_max": str(date_max),
        "train_window_rows": int(args.train_window_rows),
        "min_train_rows": int(args.min_train_rows),
        "quantiles": quantiles,
        "horizons": horizons,
        "target_modes": target_modes,
        "selection_jsons": {name: str(path) for name, path in selection_paths.items()},
        "selected_features_by_set": selected_features_by_set,
        "protocol": {
            "task": "5-day probabilistic path forecasting",
            "origin": "day t after EUA secondary/futures close",
            "path": "direct forecasts for t+1 through t+5 trading rows",
            "point_forecast": "q50/median forecast",
            "uncertainty": "q10-q90 interval by default",
            "baselines": ["path_persistence", "rolling_empirical_quantile"],
            "selection_rule": "validation only; test is report only",
        },
        "max_origins": None if args.max_origins is None else int(args.max_origins),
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
            for target_mode in target_modes
        ],
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    overrides = tree_baselines.parse_selection_json_overrides(args.selection_jsons)
    selected_features_by_set = tree_baselines.load_selected_features_by_set(args.feature_sets, overrides)
    frame = tree_baselines.load_frame(args, selected_features_by_set)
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
        features = tree_baselines.feature_columns(feature_set, selected_power)
        print(
            "run "
            f"split={run['split']} seed={run['seed']} model={run['model_family']} "
            f"feature_set={feature_set} target_mode={run['target_mode']} "
            f"window={run['train_window_rows']} horizons={manifest['horizons']} "
            f"quantiles={manifest['quantiles']} n_features={len(features)}"
        )
        predictions = evaluate_one(
            frame,
            split=str(run["split"]),
            model_family=str(run["model_family"]),
            feature_set=feature_set,
            features=features,
            seed=int(run["seed"]),
            train_window_rows=int(run["train_window_rows"]),
            min_train_rows=int(args.min_train_rows),
            target_mode=str(run["target_mode"]),
            quantiles=tuple(float(value) for value in manifest["quantiles"]),
            horizons=tuple(int(value) for value in manifest["horizons"]),
            max_origins=args.max_origins,
        )
        if predictions.empty:
            raise ValueError(f"No quantile predictions for run: {run}")
        all_predictions.append(predictions)

    for split in args.splits:
        residual_calibrated = build_residual_calibrated_baseline_for_split(
            frame,
            split=str(split),
            quantiles=manifest["quantiles"],
            horizons=manifest["horizons"],
            max_origins=args.max_origins,
        )
        if not residual_calibrated.empty:
            all_predictions.append(residual_calibrated)
        for target_mode in manifest["target_modes"]:
            empirical = build_rolling_empirical_quantile_predictions(
                frame,
                split=str(split),
                quantiles=manifest["quantiles"],
                horizons=manifest["horizons"],
                train_window_rows=int(args.train_window_rows),
                min_train_rows=int(args.min_train_rows),
                target_mode=str(target_mode),
            )
            if not empirical.empty and args.max_origins is not None:
                allowed_origins = set(frame.loc[frame["split"].astype(str).eq(str(split)), "ds"].head(int(args.max_origins)))
                empirical = empirical.loc[empirical["origin_ds"].isin(allowed_origins)].copy()
            if not empirical.empty:
                all_predictions.append(empirical)

    predictions = pd.concat(all_predictions, ignore_index=True)
    persistence = build_path_persistence_quantiles(predictions, quantiles=manifest["quantiles"])
    predictions = pd.concat([predictions, persistence], ignore_index=True).sort_values(
        ["split", "model", "origin_ds", "horizon", "quantile"]
    )
    metrics = quantile_metric_rows(predictions)
    overall = metrics.loc[metrics["horizon"].astype(str).eq("overall")].sort_values(
        ["split", "mean_pinball_loss", "median_mae", "model"]
    )

    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    overall.to_csv(args.output_dir / "overall_metrics.csv", index=False)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(overall.to_string(index=False))
    print(f"written {args.output_dir}")


if __name__ == "__main__":
    main()
