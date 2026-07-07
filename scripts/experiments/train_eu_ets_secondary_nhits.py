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
    CarbonNHITSConfig,
    _model_frame_columns,
    build_nhits_model,
    make_regular_neuralforecast_frame,
    metrics_by_horizon,
    predict_carbon_split,
    snapshot_training_model,
    training_frame_for_split,
    write_run_outputs,
)
from pjm_forecast.eu_ets_secondary_preprocessing import HIST_EXOG_COLUMNS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NHITS on EUA secondary daily dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/eu_ets/eua_secondary_neuralforecast_auction_exog_model_ready_2019_2026.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts_experiments/eu_ets_secondary_nhits"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--input-size", type=int, default=35)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--loss-name", choices=["mae", "directional_mae"], default="mae")
    parser.add_argument("--direction-loss-weight", type=float, default=0.0)
    parser.add_argument("--direction-loss-scale", type=float, default=1.0)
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
        help="Optional train-only power feature selection JSON; selected features are appended to hist_exog.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = pd.read_csv(args.input, parse_dates=["ds"])
    selected_power_hist_exog = load_selected_power_hist_exog(args.power_selection_json)
    missing_selected = [column for column in selected_power_hist_exog if column not in raw.columns]
    if missing_selected:
        raise ValueError(f"Selected power features are missing from input frame: {missing_selected}")
    hist_exog_columns = tuple(dict.fromkeys([*HIST_EXOG_COLUMNS, *selected_power_hist_exog]))
    regular = make_regular_neuralforecast_frame(raw)
    train_df = training_frame_for_split(regular, split=args.split)

    config = CarbonNHITSConfig(
        horizon=args.horizon,
        input_size=args.input_size,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_prob_theta=args.dropout,
        loss_name=args.loss_name,
        direction_loss_weight=args.direction_loss_weight,
        direction_loss_scale=args.direction_loss_scale,
        validation_size=args.validation_size,
        early_stop_patience_steps=args.early_stop_patience_steps,
        val_check_steps=args.val_check_steps,
        windows_batch_size=args.windows_batch_size,
        random_seed=args.seed,
        hist_exog_columns=hist_exog_columns if selected_power_hist_exog else None,
    )
    model = build_nhits_model(config)
    model.fit(train_df.loc[:, _model_frame_columns(model)].copy())

    predictions = predict_carbon_split(
        model,
        regular,
        split=args.split,
        horizon=config.horizon,
        model_name="nhits_secondary_daily",
        seed=config.random_seed,
        max_origins=args.max_origins,
    )
    metrics = metrics_by_horizon(predictions)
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
        model_name="nhits_secondary_daily",
        split=args.split,
    )

    for name, path in paths.items():
        print(f"{name}: {path}")
    print(f"snapshot: {snapshot_path}")
    print(metrics.sort_values("horizon").to_string(index=False))


def load_selected_power_hist_exog(path: Path | None) -> list[str]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    usage = payload.get("recommended_usage", {})
    selected = usage.get("hist_exog_add", payload.get("selected_features", []))
    if not isinstance(selected, list) or not all(isinstance(column, str) for column in selected):
        raise ValueError(f"Invalid power selection JSON format: {path}")
    return selected


if __name__ == "__main__":
    main()
