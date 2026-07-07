from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.eu_ets_secondary_nhits import (
    CarbonNeuralConfig,
    _model_frame_columns,
    build_carbon_neural_model,
    make_regular_neuralforecast_frame,
    metrics_by_horizon,
    predict_carbon_split,
    snapshot_training_model,
    training_frame_for_split,
    write_run_outputs,
)
from pjm_forecast.eu_ets_path_quantile import quantile_metric_rows
from pjm_forecast.eu_ets_secondary_preprocessing import HIST_EXOG_COLUMNS, SECONDARY_MARKET_COLUMNS
from pjm_forecast.prediction_contract import is_quantile_prediction_frame


DEFAULT_INPUT = Path(
    "data/processed/eu_ets/eua_futures_stooq_ck_f_neuralforecast_auction_exog_model_ready_2019_2026.csv"
)


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in value.split(",") if part.strip())


def parse_quantile_list(value: str) -> tuple[float, ...]:
    quantiles = _parse_float_tuple(value)
    if not quantiles:
        raise argparse.ArgumentTypeError("At least one quantile is required.")
    invalid = [quantile for quantile in quantiles if quantile <= 0.0 or quantile >= 1.0]
    if invalid:
        raise argparse.ArgumentTypeError(f"Quantiles must be within (0, 1): {invalid}")
    if 0.5 not in quantiles:
        raise argparse.ArgumentTypeError("Quantiles must include 0.5.")
    return tuple(sorted(set(quantiles)))


def parse_positive_float_list(value: str) -> tuple[float, ...]:
    values = _parse_float_tuple(value)
    invalid = [item for item in values if item <= 0.0]
    if invalid:
        raise argparse.ArgumentTypeError(f"Values must be strictly positive: {invalid}")
    return tuple(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NHITS or NBEATSx on the EUA secondary daily dataset.")
    parser.add_argument("--model", choices=["nhits", "nbeatsx"], default="nhits")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts_experiments/eu_ets_secondary_neural"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--input-size", type=int, default=35)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--loss-name", choices=["mae", "directional_mae", "mqloss", "huber_mqloss"], default="mae")
    parser.add_argument("--loss-delta", type=float, default=1.0)
    parser.add_argument("--direction-loss-weight", type=float, default=0.0)
    parser.add_argument("--direction-loss-scale", type=float, default=1.0)
    parser.add_argument("--quantiles", type=parse_quantile_list, default=())
    parser.add_argument("--quantile-weights", type=parse_positive_float_list, default=())
    parser.add_argument("--quantile-deltas", type=parse_positive_float_list, default=())
    parser.add_argument("--monotonicity-penalty", type=float, default=0.0)
    parser.add_argument("--validation-size", type=int, default=60)
    parser.add_argument("--early-stop-patience-steps", type=int, default=20)
    parser.add_argument("--val-check-steps", type=int, default=25)
    parser.add_argument("--windows-batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-origins", type=int, default=None)
    parser.add_argument(
        "--power-selection-json",
        type=Path,
        default=None,
        help="Optional train-only feature selection JSON; selected features are appended to hist_exog.",
    )
    parser.add_argument("--feature-set", default="auction", help="Label recorded in predictions/metrics for this run.")
    return parser.parse_args()


def load_selected_power_hist_exog(path: Path | None) -> list[str]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    usage = payload.get("recommended_usage", {})
    selected = usage.get("hist_exog_add", payload.get("selected_features", []))
    if not isinstance(selected, list) or not all(isinstance(column, str) for column in selected):
        raise ValueError(f"Invalid power selection JSON format: {path}")
    return selected


def hist_exog_for_feature_set(feature_set: str, selected_power_hist_exog: list[str]) -> tuple[str, ...]:
    columns: list[str] = []
    if "ohlcv" in feature_set.lower():
        columns.extend(SECONDARY_MARKET_COLUMNS)
    columns.extend(HIST_EXOG_COLUMNS)
    columns.extend(selected_power_hist_exog)
    return tuple(dict.fromkeys(columns))


def run_training(args: argparse.Namespace) -> dict[str, Path]:
    raw = pd.read_csv(args.input, parse_dates=["ds"])
    selected_power_hist_exog = load_selected_power_hist_exog(args.power_selection_json)
    missing_selected = [column for column in selected_power_hist_exog if column not in raw.columns]
    if missing_selected:
        raise ValueError(f"Selected features are missing from input frame: {missing_selected}")

    hist_exog_columns = hist_exog_for_feature_set(args.feature_set, selected_power_hist_exog)
    regular = make_regular_neuralforecast_frame(raw)
    train_df = training_frame_for_split(regular, split=args.split)
    config = CarbonNeuralConfig(
        model_family=args.model,
        horizon=args.horizon,
        input_size=args.input_size,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_prob_theta=args.dropout,
        loss_name=args.loss_name,
        loss_delta=args.loss_delta,
        direction_loss_weight=args.direction_loss_weight,
        direction_loss_scale=args.direction_loss_scale,
        quantiles=args.quantiles,
        quantile_weights=args.quantile_weights,
        quantile_deltas=args.quantile_deltas,
        monotonicity_penalty=args.monotonicity_penalty,
        validation_size=args.validation_size,
        early_stop_patience_steps=args.early_stop_patience_steps,
        val_check_steps=args.val_check_steps,
        windows_batch_size=args.windows_batch_size,
        random_seed=args.seed,
        hist_exog_columns=hist_exog_columns,
    )
    model = build_carbon_neural_model(config)
    model.fit(train_df.loc[:, _model_frame_columns(model)].copy())

    model_name = f"{args.model}_{args.feature_set}_input{args.input_size}_seed{args.seed}"
    predictions = predict_carbon_split(
        model,
        regular,
        split=args.split,
        horizon=config.horizon,
        model_name=model_name,
        seed=config.random_seed,
        max_origins=args.max_origins,
    )
    predictions["model_family"] = args.model
    predictions["feature_set"] = args.feature_set
    predictions["input_size"] = args.input_size
    if is_quantile_prediction_frame(predictions):
        metrics = quantile_metric_rows(predictions)
    else:
        metrics = metrics_by_horizon(predictions)
    metrics["model_family"] = args.model
    metrics["feature_set"] = args.feature_set
    metrics["input_size"] = args.input_size
    metrics["seed"] = args.seed
    paths = write_run_outputs(
        predictions=predictions,
        metrics=metrics,
        output_dir=args.output_dir,
        config=config,
        split=args.split,
    )
    snapshot_path = snapshot_training_model(
        model,
        train_df,
        output_dir=args.output_dir,
        model_name=model_name,
        split=args.split,
    )
    run_manifest = {
        "model": args.model,
        "feature_set": args.feature_set,
        "split": args.split,
        "seed": args.seed,
        "input_size": args.input_size,
        "max_steps": args.max_steps,
        "loss_name": args.loss_name,
        "loss_delta": args.loss_delta,
        "direction_loss_weight": args.direction_loss_weight,
        "direction_loss_scale": args.direction_loss_scale,
        "quantiles": list(args.quantiles),
        "quantile_weights": list(args.quantile_weights),
        "quantile_deltas": list(args.quantile_deltas),
        "monotonicity_penalty": args.monotonicity_penalty,
        "input": str(args.input),
        "power_selection_json": None if args.power_selection_json is None else str(args.power_selection_json),
        "selected_hist_exog": selected_power_hist_exog,
        "snapshot": str(snapshot_path),
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    paths["manifest"] = manifest_path
    paths["snapshot"] = snapshot_path
    return paths


def main() -> None:
    args = parse_args()
    paths = run_training(args)
    for name, path in paths.items():
        print(f"{name}: {path}")
    metrics = pd.read_csv(paths["metrics"])
    print(metrics.sort_values("horizon").to_string(index=False))


if __name__ == "__main__":
    main()
