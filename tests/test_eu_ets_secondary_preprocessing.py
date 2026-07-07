from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pjm_forecast.eu_ets_secondary_preprocessing import (
    FUTR_EXOG_COLUMNS,
    HIST_EXOG_COLUMNS,
    PRICE_HISTORY_COLUMNS,
    SECONDARY_MARKET_COLUMNS,
    STOOQ_FUTURES_UNIQUE_ID,
    build_secondary_feature_panel,
    build_supervised_h5_frame,
    load_stooq_ck_f_target,
    prepare_secondary_datasets,
    prepare_stooq_futures_datasets,
)


def test_build_secondary_feature_panel_uses_secondary_dates_as_spine() -> None:
    secondary = pd.DataFrame(
        {
            "unique_id": ["old"] * 8,
            "ds": pd.date_range("2026-01-01", periods=8, freq="D"),
            "y": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
        }
    )
    auction = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-05")],
            "auction_events": [1, 2],
            "auction_price_vwap_eur_per_tco2": [10.5, 13.5],
            "auction_volume_tco2": [100.0, 300.0],
            "cover_ratio": [2.0, 3.0],
        }
    )

    panel = build_secondary_feature_panel(secondary, auction, horizon=3)

    assert panel["ds"].tolist() == secondary["ds"].tolist()
    assert panel["unique_id"].unique().tolist() == ["EU_ETS_EUA_SECONDARY_ICE_CLOSEST_DEC_PROXY"]

    no_auction = panel.loc[panel["ds"] == pd.Timestamp("2026-01-03")].iloc[0]
    assert no_auction["auction_today"] == 0
    assert no_auction["auction_events"] == 0
    assert no_auction["auction_price_vwap_today"] == 0.0
    assert no_auction["last_auction_price_vwap"] == 10.5
    assert no_auction["days_since_last_auction_trading"] == 1

    before_future_auction = panel.loc[panel["ds"] == pd.Timestamp("2026-01-03")].iloc[0]
    assert before_future_auction["futr_auction_h1"] == 0
    assert before_future_auction["futr_auction_h2"] == 1
    assert before_future_auction["futr_auction_volume_h2_tco2"] == 300.0
    assert "futr_auction_price_h2" not in panel.columns
    assert "futr_auction_cover_ratio_h2" not in panel.columns


def test_build_supervised_h5_frame_drops_edges_and_has_no_duplicate_calendar_columns() -> None:
    secondary = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=35, freq="D"),
            "y": [float(value) for value in range(35)],
        }
    )
    auction = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-10"), pd.Timestamp("2026-01-20")],
            "auction_events": [1, 1, 1],
            "auction_price_vwap_eur_per_tco2": [2.0, 9.0, 19.0],
            "auction_volume_tco2": [100.0, 200.0, 300.0],
            "cover_ratio": [1.5, 2.5, 3.5],
        }
    )
    panel = build_secondary_feature_panel(secondary, auction, horizon=5)

    supervised = build_supervised_h5_frame(panel, horizon=5, min_history_rows=20)

    first = supervised.iloc[0]
    assert first["ds"] == pd.Timestamp("2026-01-21")
    assert first["y_h1"] == 21.0
    assert first["y_h5"] == 25.0
    assert supervised["ds"].max() == pd.Timestamp("2026-01-30")
    assert not supervised.isna().any().any()
    assert not any(column.endswith(".1") for column in supervised.columns)
    assert all(column in supervised.columns for column in PRICE_HISTORY_COLUMNS)
    assert all(column in supervised.columns for column in HIST_EXOG_COLUMNS)
    assert all(column in supervised.columns for column in FUTR_EXOG_COLUMNS)


def test_prepare_secondary_datasets_writes_manifest_and_model_ready_outputs(tmp_path) -> None:
    secondary_path = tmp_path / "secondary.csv"
    auction_path = tmp_path / "auction.csv"
    output_dir = tmp_path / "processed"
    pd.DataFrame(
        {
            "unique_id": ["source"] * 40,
            "ds": pd.date_range("2026-01-01", periods=40, freq="D"),
            "y": [float(value) for value in range(40)],
        }
    ).to_csv(secondary_path, index=False)
    pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-10"), pd.Timestamp("2026-01-20")],
            "auction_events": [1, 1, 1],
            "auction_price_vwap_eur_per_tco2": [2.0, 9.0, 19.0],
            "auction_volume_tco2": [100.0, 200.0, 300.0],
            "cover_ratio": [1.5, 2.5, 3.5],
        }
    ).to_csv(auction_path, index=False)

    outputs = prepare_secondary_datasets(
        secondary_input=secondary_path,
        auction_daily_input=auction_path,
        output_dir=output_dir,
        horizon=5,
        min_history_rows=20,
    )

    supervised = pd.read_csv(outputs["supervised_h5_model_ready"], parse_dates=["ds"])
    neural = pd.read_csv(outputs["neuralforecast_model_ready"], parse_dates=["ds"])
    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))

    assert len(supervised) == 15
    assert len(neural) == 38
    assert supervised.isna().sum().sum() == 0
    assert neural.isna().sum().sum() == 0
    assert manifest["protocol"]["horizon"] == "t+1 through t+5 secondary trading days"
    assert "futr_auction_price_h1" not in manifest["column_groups"]["futr_exog"]


def test_load_stooq_ck_f_target_maps_ohlcv_and_split(tmp_path) -> None:
    stooq_path = tmp_path / "ck_f.csv"
    pd.DataFrame(
        {
            "date": pd.date_range("2026-01-02", periods=6, freq="B"),
            "open": [10.0, 10.5, 11.0, 10.8, 11.2, 11.4],
            "high": [10.8, 11.0, 11.5, 11.3, 11.7, 11.8],
            "low": [9.8, 10.2, 10.7, 10.5, 10.9, 11.1],
            "close": [10.4, 10.9, 10.9, 11.1, 11.5, 11.6],
            "volume": [100, 110, 120, 130, 140, 150],
            "open_interest": [1000, 1005, 1010, 1015, 1020, 1025],
            "change": [None, 0.5, 0.0, 0.2, 0.4, 0.1],
            "change_pct": [None, 0.048, 0.0, 0.018, 0.036, 0.009],
        }
    ).to_csv(stooq_path, index=False)

    target = load_stooq_ck_f_target(stooq_path)

    assert target["unique_id"].unique().tolist() == [STOOQ_FUTURES_UNIQUE_ID]
    assert target["y"].tolist() == target["close"].tolist()
    assert {"open", "high", "low", "volume", "open_interest"} <= set(target.columns)
    assert target["split"].eq("test").all()


def test_load_stooq_ck_f_target_keeps_train_validation_blackout_gap_out_of_test(tmp_path) -> None:
    stooq_path = tmp_path / "ck_f.csv"
    dates = pd.to_datetime(["2023-12-18", "2023-12-19", "2023-12-29", "2024-01-02", "2024-12-16", "2024-12-17"])
    pd.DataFrame(
        {
            "date": dates,
            "open": [70.0, 70.5, 71.0, 71.5, 72.0, 72.5],
            "high": [70.8, 71.0, 71.5, 72.0, 72.5, 73.0],
            "low": [69.8, 70.0, 70.5, 71.0, 71.5, 72.0],
            "close": [70.4, 70.9, 71.2, 71.8, 72.2, 72.7],
            "volume": [100, 110, 120, 130, 140, 150],
            "open_interest": [1000, 1005, 1010, 1015, 1020, 1025],
        }
    ).to_csv(stooq_path, index=False)

    target = load_stooq_ck_f_target(stooq_path)
    splits = target.set_index("ds")["split"].to_dict()

    assert splits[pd.Timestamp("2023-12-18")] == "train"
    assert splits[pd.Timestamp("2023-12-19")] == "gap"
    assert splits[pd.Timestamp("2023-12-29")] == "gap"
    assert splits[pd.Timestamp("2024-01-02")] == "validation"
    assert splits[pd.Timestamp("2024-12-16")] == "validation"
    assert splits[pd.Timestamp("2024-12-17")] == "test"


def test_build_secondary_feature_panel_adds_origin_ohlcv_features() -> None:
    secondary = pd.DataFrame(
        {
            "unique_id": [STOOQ_FUTURES_UNIQUE_ID] * 8,
            "ds": pd.date_range("2026-01-01", periods=8, freq="D"),
            "y": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            "open": [9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5],
            "high": [10.2, 11.3, 12.4, 13.4, 14.5, 15.5, 16.5, 17.5],
            "low": [9.2, 10.2, 11.2, 12.2, 13.2, 14.2, 15.2, 16.2],
            "volume": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            "open_interest": [1000.0, 1005.0, 1010.0, 1015.0, 1020.0, 1025.0, 1030.0, 1035.0],
        }
    )
    auction = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05")],
            "auction_events": [1, 1],
            "auction_price_vwap_eur_per_tco2": [10.0, 13.0],
            "auction_volume_tco2": [100.0, 200.0],
            "cover_ratio": [2.0, 3.0],
        }
    )

    panel = build_secondary_feature_panel(secondary, auction, horizon=2)

    assert panel["unique_id"].unique().tolist() == [STOOQ_FUTURES_UNIQUE_ID]
    assert all(column in panel.columns for column in SECONDARY_MARKET_COLUMNS)
    row = panel.loc[panel["ds"] == pd.Timestamp("2026-01-02")].iloc[0]
    assert row["origin_open"] == 10.5
    assert row["origin_high_low_range"] == pytest.approx(1.1)
    assert row["origin_intraday_return"] == pytest.approx(11.0 / 10.5 - 1.0)


def test_build_secondary_feature_panel_keeps_secondary_market_returns_finite() -> None:
    secondary = pd.DataFrame(
        {
            "unique_id": [STOOQ_FUTURES_UNIQUE_ID] * 8,
            "ds": pd.date_range("2026-01-01", periods=8, freq="D"),
            "y": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            "open": [9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5],
            "high": [10.2, 11.3, 12.4, 13.4, 14.5, 15.5, 16.5, 17.5],
            "low": [9.2, 10.2, 11.2, 12.2, 13.2, 14.2, 15.2, 16.2],
            "volume": [0.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            "open_interest": [0.0, 1005.0, 1010.0, 1015.0, 1020.0, 1025.0, 1030.0, 1035.0],
        }
    )
    auction = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05")],
            "auction_events": [1, 1],
            "auction_price_vwap_eur_per_tco2": [10.0, 13.0],
            "auction_volume_tco2": [100.0, 200.0],
            "cover_ratio": [2.0, 3.0],
        }
    )

    panel = build_secondary_feature_panel(secondary, auction, horizon=2)

    assert np.isfinite(panel["origin_volume_return_1d"].dropna()).all()
    assert np.isfinite(panel["origin_open_interest_return_1d"].dropna()).all()


def test_prepare_stooq_futures_datasets_writes_named_outputs(tmp_path) -> None:
    stooq_path = tmp_path / "ck_f.csv"
    auction_path = tmp_path / "auction.csv"
    dates = pd.date_range("2023-12-01", periods=40, freq="B")
    pd.DataFrame(
        {
            "date": dates,
            "open": [70.0 + index for index in range(len(dates))],
            "high": [70.5 + index for index in range(len(dates))],
            "low": [69.5 + index for index in range(len(dates))],
            "close": [70.2 + index for index in range(len(dates))],
            "volume": [1000 + index for index in range(len(dates))],
            "open_interest": [2000 + index for index in range(len(dates))],
        }
    ).to_csv(stooq_path, index=False)
    pd.DataFrame(
        {
            "ds": [dates[0], dates[5], dates[10]],
            "auction_events": [1, 1, 1],
            "auction_price_vwap_eur_per_tco2": [70.0, 75.0, 80.0],
            "auction_volume_tco2": [100.0, 110.0, 120.0],
            "cover_ratio": [2.0, 2.1, 2.2],
        }
    ).to_csv(auction_path, index=False)

    outputs = prepare_stooq_futures_datasets(
        stooq_input=stooq_path,
        auction_daily_input=auction_path,
        output_dir=tmp_path / "processed",
        horizon=2,
        min_history_rows=5,
    )

    assert outputs["target"].name == "eua_futures_stooq_ck_f_daily_target_2019_2026.csv"
    assert outputs["supervised_h5_model_ready"].exists()
    manifest = json.loads(outputs["manifest"].read_text(encoding="utf-8"))
    assert manifest["protocol"]["target"] == "Stooq CK.F continuous EUA futures close"
    assert manifest["column_groups"]["secondary_market"] == SECONDARY_MARKET_COLUMNS


def test_secondary_preprocessing_rejects_duplicate_dates() -> None:
    secondary = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")],
            "y": [10.0, 11.0],
        }
    )
    auction = pd.DataFrame(
        columns=["ds", "auction_events", "auction_price_vwap_eur_per_tco2", "auction_volume_tco2", "cover_ratio"]
    )

    with pytest.raises(ValueError, match="duplicate"):
        build_secondary_feature_panel(secondary, auction)
