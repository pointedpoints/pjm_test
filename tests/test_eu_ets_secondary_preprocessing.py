from __future__ import annotations

import json

import pandas as pd
import pytest

from pjm_forecast.eu_ets_secondary_preprocessing import (
    FUTR_EXOG_COLUMNS,
    HIST_EXOG_COLUMNS,
    PRICE_HISTORY_COLUMNS,
    build_secondary_feature_panel,
    build_supervised_h5_frame,
    prepare_secondary_datasets,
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
