from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

import pandas as pd


EEX_EUA_AUCTION_URL_TEMPLATE = (
    "https://public.eex-group.com/eex/eua-auction-report/"
    "emission-spot-primary-market-auction-report-{year}-data.xlsx"
)
EEX_EUA_AUCTION_SHEET_NAME = "Primary Market Auction"
EEX_EUA_AUCTION_HEADER_ROW = 5
EEX_EUA_BID_PRESSURE_COLUMN_MAP = {
    "Total Amount of Bids": "total_amount_of_bids_tco2",
    "Number of bids submitted": "number_of_bids",
    "Number of successful bids": "number_of_successful_bids",
    "Minimum Bid €/tCO2": "minimum_bid_eur_tco2",
    "Maximum Bid €/tCO2": "maximum_bid_eur_tco2",
    "Mean €/tCO2": "mean_bid_eur_tco2",
    "Median €/tCO2": "median_bid_eur_tco2",
    "Average number of bids per bidder": "average_number_of_bids_per_bidder",
    "Average bid size": "average_bid_size_tco2",
    "Average volume bid per bidder": "average_volume_bid_per_bidder_tco2",
}


def normalize_eua_auction_workbook(path: Path, *, year: int) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=EEX_EUA_AUCTION_SHEET_NAME, header=None)
    if len(raw) <= EEX_EUA_AUCTION_HEADER_ROW:
        raise ValueError(f"EEX EUA auction workbook has no header row: {path}")

    header = [str(value) if pd.notna(value) else "" for value in raw.iloc[EEX_EUA_AUCTION_HEADER_ROW].tolist()]
    frame = raw.iloc[EEX_EUA_AUCTION_HEADER_ROW + 1 :].copy()
    frame.columns = header

    required = [
        "Date",
        "Auction Name",
        "Contract",
        "Status",
        "Auction Price €/tCO2",
        "Auction Volume tCO2",
        *EEX_EUA_BID_PRESSURE_COLUMN_MAP,
    ]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"EEX EUA auction workbook is missing required columns: {missing}")

    normalized = frame.loc[:, required].copy()
    normalized = normalized[normalized["Date"].notna()].copy()
    normalized["status"] = normalized["Status"].astype(str).str.strip().str.lower()
    normalized = normalized[normalized["status"] == "successful"].copy()
    normalized["ds"] = pd.to_datetime(normalized["Date"], utc=False).dt.normalize()
    if normalized["ds"].dt.tz is not None:
        raise ValueError("EEX EUA auction dates must be timezone-naive.")

    normalized["y"] = pd.to_numeric(normalized["Auction Price €/tCO2"], errors="coerce")
    normalized["auction_volume_tco2"] = pd.to_numeric(normalized["Auction Volume tCO2"], errors="coerce")
    for raw_name, output_name in EEX_EUA_BID_PRESSURE_COLUMN_MAP.items():
        normalized[output_name] = pd.to_numeric(normalized[raw_name], errors="coerce")
    normalized["bid_cover_ratio"] = normalized["total_amount_of_bids_tco2"] / normalized["auction_volume_tco2"].replace(0.0, pd.NA)

    numeric_columns = [
        "ds",
        "y",
        "auction_volume_tco2",
        *EEX_EUA_BID_PRESSURE_COLUMN_MAP.values(),
        "bid_cover_ratio",
    ]
    if normalized[numeric_columns].isna().any().any():
        missing_counts = normalized[numeric_columns].isna().sum()
        raise ValueError(f"EEX EUA auction workbook contains missing normalized values: {missing_counts.to_dict()}")

    normalized["auction_name"] = normalized["Auction Name"].astype(str)
    normalized["auction_region"] = normalized["auction_name"].map(_auction_region)
    normalized["contract"] = normalized["Contract"].astype(str)
    normalized["source_year"] = int(year)

    result = normalized.loc[
        :,
        [
            "ds",
            "y",
            "auction_name",
            "auction_region",
            "contract",
            "status",
            "auction_volume_tco2",
            "total_amount_of_bids_tco2",
            "number_of_bids",
            "number_of_successful_bids",
            "minimum_bid_eur_tco2",
            "maximum_bid_eur_tco2",
            "mean_bid_eur_tco2",
            "median_bid_eur_tco2",
            "average_number_of_bids_per_bidder",
            "average_bid_size_tco2",
            "average_volume_bid_per_bidder_tco2",
            "bid_cover_ratio",
            "source_year",
        ],
    ].sort_values("ds")
    return result.reset_index(drop=True)


def load_or_download_eua_auction_workbook(year: int, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"emission-spot-primary-market-auction-report-{year}-data.xlsx"
    if target.exists():
        return target

    url = EEX_EUA_AUCTION_URL_TEMPLATE.format(year=year)
    with urlopen(url) as response:
        target.write_bytes(response.read())
    return target


def build_eua_auction_target_frame(years: range | list[int], cache_dir: Path) -> pd.DataFrame:
    frames = []
    for year in years:
        workbook_path = load_or_download_eua_auction_workbook(int(year), cache_dir)
        frames.append(normalize_eua_auction_workbook(workbook_path, year=int(year)))
    if not frames:
        raise ValueError("At least one year is required to build the EUA auction target frame.")

    result = pd.concat(frames, axis=0, ignore_index=True).sort_values("ds").reset_index(drop=True)
    return result


def aggregate_eua_auction_daily(auction_events: pd.DataFrame) -> pd.DataFrame:
    required = [
        "ds",
        "y",
        "auction_volume_tco2",
        "auction_region",
        "total_amount_of_bids_tco2",
        "number_of_bids",
        "number_of_successful_bids",
        "minimum_bid_eur_tco2",
        "maximum_bid_eur_tco2",
        "mean_bid_eur_tco2",
        "median_bid_eur_tco2",
    ]
    missing = [column for column in required if column not in auction_events.columns]
    if missing:
        raise ValueError(f"EUA auction event frame is missing required columns: {missing}")

    normalized = auction_events.loc[:, required].copy()
    normalized["ds"] = pd.to_datetime(normalized["ds"], utc=False).dt.normalize()
    normalized["y"] = pd.to_numeric(normalized["y"], errors="coerce")
    numeric_inputs = [column for column in required if column not in {"ds", "auction_region"}]
    for column in numeric_inputs:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce")
    if normalized[["ds", *numeric_inputs]].isna().any().any():
        missing_counts = normalized[["ds", *numeric_inputs]].isna().sum()
        raise ValueError(f"EUA auction events contain missing daily aggregation inputs: {missing_counts.to_dict()}")

    rows = []
    for ds, day_frame in normalized.groupby("ds", sort=True):
        volume = day_frame["auction_volume_tco2"].astype(float)
        total_volume = float(volume.sum())
        if total_volume <= 0.0:
            raise ValueError(f"EUA auction day has non-positive total volume: {pd.Timestamp(ds).date()}")
        weighted_price = float((day_frame["y"].astype(float) * volume).sum() / total_volume)
        total_bids = float(day_frame["total_amount_of_bids_tco2"].astype(float).sum())
        rows.append(
            {
                "ds": pd.Timestamp(ds),
                "y": weighted_price,
                "auction_volume_tco2": total_volume,
                "total_amount_of_bids_tco2": total_bids,
                "number_of_bids": float(day_frame["number_of_bids"].astype(float).sum()),
                "number_of_successful_bids": float(day_frame["number_of_successful_bids"].astype(float).sum()),
                "minimum_bid_eur_tco2": float(day_frame["minimum_bid_eur_tco2"].astype(float).min()),
                "maximum_bid_eur_tco2": float(day_frame["maximum_bid_eur_tco2"].astype(float).max()),
                "mean_bid_eur_tco2": _weighted_mean(day_frame["mean_bid_eur_tco2"], volume),
                "median_bid_eur_tco2": _weighted_mean(day_frame["median_bid_eur_tco2"], volume),
                "bid_cover_ratio": total_bids / total_volume,
                "auction_event_count": int(len(day_frame)),
                "auction_regions": ",".join(sorted({str(value) for value in day_frame["auction_region"]})),
            }
        )
    return pd.DataFrame(rows)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    return float((values.astype(float) * weights.astype(float)).sum() / weights.astype(float).sum())


def _auction_region(auction_name: str) -> str:
    tokens = auction_name.strip().split()
    if not tokens:
        return "UNKNOWN"
    return tokens[-1]
