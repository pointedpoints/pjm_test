from __future__ import annotations

import argparse
from pathlib import Path

from pjm_forecast.data.eu_ets import aggregate_eua_auction_daily, build_eua_auction_target_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare public EEX EUA auction target data.")
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/eu_ets/eex_auction_workbooks"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/eu_ets/eua_auction_events.csv"))
    parser.add_argument("--daily-output", type=Path, default=Path("data/raw/eu_ets/eua_auction_daily.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.end_year < args.start_year:
        raise ValueError("--end-year must be greater than or equal to --start-year.")

    target = build_eua_auction_target_frame(range(args.start_year, args.end_year + 1), args.cache_dir)
    daily = aggregate_eua_auction_daily(target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.daily_output.parent.mkdir(parents=True, exist_ok=True)
    target.to_csv(args.output, index=False)
    daily.to_csv(args.daily_output, index=False)
    print(
        f"Wrote {len(target)} EUA auction event rows to {args.output} "
        f"({target['ds'].min().date()} to {target['ds'].max().date()})."
    )
    print(
        f"Wrote {len(daily)} daily EUA auction target rows to {args.daily_output} "
        f"({daily['ds'].min().date()} to {daily['ds'].max().date()})."
    )


if __name__ == "__main__":
    main()
