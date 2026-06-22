from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pjm_forecast.eu_ets_secondary_baselines import (
    DEFAULT_MODELS,
    evaluate_secondary_baselines,
    tune_secondary_baseline_params,
    write_secondary_baseline_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EUA secondary-market h=5 baseline models.")
    parser.add_argument(
        "--supervised-input",
        type=Path,
        default=Path("data/processed/eu_ets/eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts_experiments/eu_ets_secondary_baselines"))
    parser.add_argument("--train-window-rows", type=int, default=600)
    parser.add_argument("--min-train-rows", type=int, default=500)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--skip-tuning", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    supervised = pd.read_csv(args.supervised_input, parse_dates=["ds"])
    ridge_alpha = 1.0
    xgboost_params = None
    tuning = {"selection_metric": "not_run"}
    if not args.skip_tuning:
        tuning = tune_secondary_baseline_params(
            supervised,
            train_window_rows=args.train_window_rows,
            min_train_rows=args.min_train_rows,
        )
        ridge_alpha = float(tuning["ridge_alpha"])
        xgboost_params = tuning.get("xgboost_params")

    predictions, metrics = evaluate_secondary_baselines(
        supervised,
        models=args.models,
        split="test",
        train_window_rows=args.train_window_rows,
        min_train_rows=args.min_train_rows,
        ridge_alpha=ridge_alpha,
        xgboost_params=xgboost_params if isinstance(xgboost_params, dict) else None,
    )
    outputs = write_secondary_baseline_outputs(predictions, metrics, args.output_dir)
    tuning_path = args.output_dir / "tuning.json"
    tuning_path.write_text(json.dumps(tuning, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, path in outputs.items():
        print(f"{name}: {path}")
    print(f"tuning: {tuning_path}")
    print(metrics[metrics["horizon"] == "overall"].sort_values("mae").to_string(index=False))


if __name__ == "__main__":
    main()
