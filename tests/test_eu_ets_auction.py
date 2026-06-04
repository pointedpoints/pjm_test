from __future__ import annotations

from pathlib import Path

import pandas as pd

from pjm_forecast.data.eu_ets import (
    EEX_EUA_AUCTION_URL_TEMPLATE,
    aggregate_eua_auction_daily,
    normalize_eua_auction_workbook,
)


def test_normalize_eua_auction_workbook_extracts_canonical_target(tmp_path: Path) -> None:
    workbook_path = tmp_path / "auction.xlsx"
    rows = [
        [None] * 8,
        [None] * 8,
        [None] * 8,
        [None] * 8,
        [None] * 8,
        [
            None,
            "Date",
            "Time",
            "Auction Name",
            "Contract",
            "Status",
            "Auction Price €/tCO2",
            "Minimum Bid €/tCO2",
            "Maximum Bid €/tCO2",
            "Mean €/tCO2",
            "Median €/tCO2",
            "Auction Volume tCO2",
            "Total Amount of Bids",
            "Number of bids submitted",
            "Number of successful bids",
            "Average number of bids per bidder",
            "Average bid size",
            "Average volume bid per bidder",
        ],
        [
            None,
            pd.Timestamp("2026-06-01"),
            pd.Timestamp("2026-06-01 11:00:26.692"),
            "Auction 4. Period CAP3 EU",
            "T3PA",
            "successful",
            78.2,
            70.0,
            83.0,
            75.44,
            77.86,
            3_198_500,
            4_611_000,
            118,
            34,
            6.21,
            39_076,
            242_684,
        ],
        [
            None,
            pd.Timestamp("2026-05-29"),
            pd.Timestamp("2026-05-29 11:00:28.592"),
            "Auction 4. Period DE",
            "T3PA",
            "successful",
            79.37,
            42.0,
            90.0,
            78.24,
            79.17,
            1_093_000,
            2_235_500,
            53,
            15,
            3.12,
            42_179,
            131_500,
        ],
        [
            None,
            pd.Timestamp("2026-05-28"),
            pd.Timestamp("2026-05-28 11:00:26.778"),
            "Auction 4. Period CAP3 EU",
            "T3PA",
            "cancelled",
            77.67,
            0.03,
            90.0,
            74.15,
            77.79,
            2_712_500,
            3_533_000,
            103,
            59,
            4.9,
            34_301,
            168_238,
        ],
    ]
    pd.DataFrame(rows).to_excel(workbook_path, sheet_name="Primary Market Auction", header=False, index=False)

    normalized = normalize_eua_auction_workbook(workbook_path, year=2026)

    assert list(normalized.columns) == [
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
    ]
    assert normalized["ds"].dt.tz is None
    assert normalized["ds"].tolist() == [pd.Timestamp("2026-05-29"), pd.Timestamp("2026-06-01")]
    assert normalized["y"].tolist() == [79.37, 78.2]
    assert normalized["auction_region"].tolist() == ["DE", "EU"]
    assert normalized["auction_volume_tco2"].tolist() == [1_093_000.0, 3_198_500.0]
    assert normalized["number_of_bids"].tolist() == [53.0, 118.0]
    assert normalized["bid_cover_ratio"].round(6).tolist() == [round(2_235_500 / 1_093_000, 6), round(4_611_000 / 3_198_500, 6)]


def test_eex_eua_auction_url_template_points_to_public_yearly_workbooks() -> None:
    assert EEX_EUA_AUCTION_URL_TEMPLATE.format(year=2026).endswith(
        "/emission-spot-primary-market-auction-report-2026-data.xlsx"
    )


def test_aggregate_eua_auction_daily_volume_weights_same_day_events() -> None:
    auction_events = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2020-01-15"), pd.Timestamp("2020-01-15")],
            "y": [20.0, 40.0],
            "auction_name": ["Auction 4. Period CAP3 EU", "Auction 4. Period CAP3 PL"],
            "auction_region": ["EU", "PL"],
            "contract": ["T3PA", "T3PA"],
            "status": ["successful", "successful"],
            "auction_volume_tco2": [100.0, 300.0],
            "total_amount_of_bids_tco2": [250.0, 900.0],
            "number_of_bids": [10.0, 30.0],
            "number_of_successful_bids": [2.0, 3.0],
            "minimum_bid_eur_tco2": [18.0, 19.0],
            "maximum_bid_eur_tco2": [45.0, 55.0],
            "mean_bid_eur_tco2": [22.0, 42.0],
            "median_bid_eur_tco2": [21.0, 39.0],
            "average_number_of_bids_per_bidder": [2.0, 3.0],
            "average_bid_size_tco2": [25.0, 30.0],
            "average_volume_bid_per_bidder_tco2": [50.0, 60.0],
            "bid_cover_ratio": [2.5, 3.0],
            "source_year": [2020, 2020],
        }
    )

    daily = aggregate_eua_auction_daily(auction_events)

    assert list(daily.columns) == [
        "ds",
        "y",
        "auction_volume_tco2",
        "total_amount_of_bids_tco2",
        "number_of_bids",
        "number_of_successful_bids",
        "minimum_bid_eur_tco2",
        "maximum_bid_eur_tco2",
        "mean_bid_eur_tco2",
        "median_bid_eur_tco2",
        "bid_cover_ratio",
        "auction_event_count",
        "auction_regions",
    ]
    assert daily.loc[0, "y"] == 35.0
    assert daily.loc[0, "auction_volume_tco2"] == 400.0
    assert daily.loc[0, "total_amount_of_bids_tco2"] == 1150.0
    assert daily.loc[0, "number_of_bids"] == 40.0
    assert daily.loc[0, "minimum_bid_eur_tco2"] == 18.0
    assert daily.loc[0, "maximum_bid_eur_tco2"] == 55.0
    assert daily.loc[0, "mean_bid_eur_tco2"] == 37.0
    assert daily.loc[0, "median_bid_eur_tco2"] == 34.5
    assert daily.loc[0, "bid_cover_ratio"] == 1150.0 / 400.0
    assert daily.loc[0, "auction_event_count"] == 2
    assert daily.loc[0, "auction_regions"] == "EU,PL"
