from __future__ import annotations

import argparse
from pathlib import Path

from pjm_forecast.eu_ets_secondary_preprocessing import prepare_stooq_futures_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Stooq CK.F EUA futures target datasets.")
    parser.add_argument(
        "--stooq-input",
        type=Path,
        default=Path("data/raw/eu_ets/stooq/ck_f_stooq_html_20190101_20260626_complete_normalized.csv"),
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
    outputs = prepare_stooq_futures_datasets(
        stooq_input=args.stooq_input,
        auction_daily_input=args.auction_daily_input,
        output_dir=args.output_dir,
        horizon=args.horizon,
        min_history_rows=args.min_history_rows,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
