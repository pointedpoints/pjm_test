from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pjm_forecast.eu_ets_benchmark import run_daily_eua_baselines, run_daily_eua_ridge_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate daily EUA auction target baselines.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/eu_ets/eua_auction_daily.csv"))
    parser.add_argument("--split-date", type=str, default="2025-01-01")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts_experiments/eu_ets_auction_baseline"))
    parser.add_argument("--ridge-train-window-rows", type=int, default=500)
    parser.add_argument("--ridge-min-train-rows", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    daily = pd.read_csv(args.input, parse_dates=["ds"])
    predictions, metrics = run_daily_eua_baselines(daily, split_date=pd.Timestamp(args.split_date))
    ridge_predictions, ridge_metrics = run_daily_eua_ridge_benchmark(
        daily,
        split_date=pd.Timestamp(args.split_date),
        train_window_rows=args.ridge_train_window_rows,
        min_train_rows=args.ridge_min_train_rows,
    )
    bid_predictions, bid_metrics = run_daily_eua_ridge_benchmark(
        daily,
        split_date=pd.Timestamp(args.split_date),
        train_window_rows=args.ridge_train_window_rows,
        min_train_rows=args.ridge_min_train_rows,
        include_optional_signals=True,
        model_name="ridge_bid_pressure",
    )
    predictions = pd.concat([predictions, ridge_predictions, bid_predictions], axis=0, ignore_index=True, sort=False)
    metrics = pd.concat([metrics, ridge_metrics, bid_metrics], axis=0, ignore_index=True, sort=False).sort_values("mae")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.csv"
    metrics_path = args.output_dir / "metrics.csv"
    predictions.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    print(f"Wrote {len(predictions)} predictions to {predictions_path}.")
    print(f"Wrote metrics to {metrics_path}.")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
