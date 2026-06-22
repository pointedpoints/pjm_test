from __future__ import annotations

import argparse
from pathlib import Path

from pjm_forecast.eu_ets_secondary_preprocessing import prepare_secondary_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare EUA secondary target datasets with EEX auction exogenous features.")
    parser.add_argument(
        "--secondary-input",
        type=Path,
        default=Path("data/processed/eu_ets/icap_eua_secondary_daily_target_2019_2026.csv"),
    )
    parser.add_argument(
        "--auction-daily-input",
        type=Path,
        default=Path("data/raw/eu_ets/eex_eua_auction_daily_2019_2026.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/eu_ets"))
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--min-history-rows", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = prepare_secondary_datasets(
        secondary_input=args.secondary_input,
        auction_daily_input=args.auction_daily_input,
        output_dir=args.output_dir,
        horizon=args.horizon,
        min_history_rows=args.min_history_rows,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
