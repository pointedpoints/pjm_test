from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from pjm_forecast.config import load_config
from pjm_forecast.data.ingress import prepare_dataset


def _write_weather_ready_csv(path: Path) -> Path:
    rows = []
    start = pd.Timestamp("2024-01-01 00:00:00")
    for offset in range(24 * 40):
        ts = start + pd.Timedelta(hours=offset)
        rows.append(
            {
                "Date": ts,
                "Zonal COMED price": float(offset),
                "System load forecast": float(10_000 + offset),
                "Zonal COMED load foecast": float(2_000 + offset),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _write_config(tmp_path: Path, csv_path: Path) -> Path:
    payload = yaml.safe_load(Path("configs/pjm_day_ahead_current_processed.yaml").read_text(encoding="utf-8"))
    payload["project"]["root_override"] = str(tmp_path / "run")
    payload["dataset"]["local_csv_path"] = str(csv_path)
    payload["backtest"]["years_test"] = 0
    payload["backtest"]["validation_days"] = 14
    payload["backtest"]["rolling_window_days"] = 14
    payload["fuel"]["enabled"] = False
    payload["features"]["future_exog"] = [
        column for column in payload["features"]["future_exog"] if not str(column).startswith("ng_")
    ]
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


def test_prepare_dataset_handles_official_weather_ready_source_with_weather_enrichment(tmp_path: Path) -> None:
    csv_path = _write_weather_ready_csv(tmp_path / "raw" / "weather_ready.csv")
    config = load_config(_write_config(tmp_path, csv_path))

    def _fake_weather(cfg, ds_index, raw_dir):
        del cfg, raw_dir
        return pd.DataFrame(
            {
                "ds": pd.to_datetime(ds_index, utc=False),
                "weather_temp_mean": [1.0] * len(ds_index),
                "weather_temp_spread": [2.0] * len(ds_index),
                "weather_apparent_temp_mean": [0.5] * len(ds_index),
                "weather_wind_speed_mean": [3.0] * len(ds_index),
                "weather_cloud_cover_mean": [75.0] * len(ds_index),
                "weather_precip_area_fraction": [0.25] * len(ds_index),
            }
        )

    result = prepare_dataset(config, tmp_path / "raw", weather_builder=_fake_weather)

    assert result.weather_df is not None
    assert len(result.prepared.panel_df) == 24 * 40
    assert "weather_cloud_cover_mean" in result.prepared.panel_df.columns
    assert "weather_cloud_cover_mean" in result.prepared.feature_df.columns
    assert "weather_cloud_cover_mean_lag_24" not in result.prepared.feature_df.columns
    assert "spike_score" in result.prepared.feature_df.columns
    assert result.prepared.panel_df["ds"].min() == pd.Timestamp("2024-01-01 00:00:00")


def test_prepare_dataset_joins_fuel_features_from_prior_available_daily_close(tmp_path: Path) -> None:
    csv_path = _write_weather_ready_csv(tmp_path / "raw" / "weather_ready.csv")
    fuel_path = tmp_path / "raw" / "fuel" / "natural_gas.csv"
    fuel_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2023-12-29",
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                ]
            ),
            "henry_hub_spot_ffill": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            "ng_fut_close_ffill": [100.0, 110.0, 121.0, 133.1, 146.41, 161.051],
        }
    ).to_csv(fuel_path, index=False)

    payload = yaml.safe_load(Path("configs/pjm_day_ahead_current_processed.yaml").read_text(encoding="utf-8"))
    payload["project"]["root_override"] = str(tmp_path / "run")
    payload["dataset"]["local_csv_path"] = str(csv_path)
    payload["backtest"]["years_test"] = 0
    payload["backtest"]["validation_days"] = 14
    payload["backtest"]["rolling_window_days"] = 14
    payload["fuel"] = {
        "enabled": True,
        "source_path": str(fuel_path),
        "date_col": "date",
        "columns": {
            "ng_spot_hh_prior": "henry_hub_spot_ffill",
            "ng_fut_close_prior": "ng_fut_close_ffill",
        },
        "derived_features": [
            {
                "kind": "pct_change",
                "source": "ng_fut_close_ffill",
                "periods": 1,
                "name": "ng_fut_close_ret_1d",
            }
        ],
    }
    payload["features"]["future_exog"] = [
        column for column in payload["features"]["future_exog"] if not str(column).startswith("ng_")
    ]
    payload["features"]["future_exog"].extend(["ng_spot_hh_prior", "ng_fut_close_prior", "ng_fut_close_ret_1d"])
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    config = load_config(config_path)

    def _fake_weather(cfg, ds_index, raw_dir):
        del cfg, raw_dir
        return pd.DataFrame(
            {
                "ds": pd.to_datetime(ds_index, utc=False),
                "weather_temp_mean": [1.0] * len(ds_index),
                "weather_temp_spread": [2.0] * len(ds_index),
                "weather_apparent_temp_mean": [0.5] * len(ds_index),
                "weather_wind_speed_mean": [3.0] * len(ds_index),
                "weather_cloud_cover_mean": [75.0] * len(ds_index),
                "weather_precip_area_fraction": [0.25] * len(ds_index),
            }
        )

    result = prepare_dataset(config, tmp_path / "raw", weather_builder=_fake_weather)
    feature_df = result.prepared.feature_df
    jan_1 = feature_df.loc[feature_df["ds"].dt.normalize() == pd.Timestamp("2024-01-01")]
    jan_2 = feature_df.loc[feature_df["ds"].dt.normalize() == pd.Timestamp("2024-01-02")]

    assert jan_1["ng_spot_hh_prior"].eq(10.0).all()
    assert jan_1["ng_fut_close_prior"].eq(100.0).all()
    assert jan_2["ng_spot_hh_prior"].eq(11.0).all()
    assert jan_2["ng_fut_close_prior"].eq(110.0).all()
    assert jan_2["ng_fut_close_ret_1d"].round(10).eq(0.1).all()
    assert "ng_fut_close_prior" in result.prepared.schema.nbeatsx_futr_exog_columns()


def test_prepare_dataset_can_drop_initial_rows_without_prior_fuel_data(tmp_path: Path) -> None:
    csv_path = _write_weather_ready_csv(tmp_path / "raw" / "weather_ready.csv")
    fuel_path = tmp_path / "raw" / "fuel" / "natural_gas.csv"
    fuel_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
            "ng_fut_close_ffill": [100.0, 110.0, 121.0],
        }
    ).to_csv(fuel_path, index=False)

    payload = yaml.safe_load(Path("configs/pjm_day_ahead_current_processed.yaml").read_text(encoding="utf-8"))
    payload["project"]["root_override"] = str(tmp_path / "run")
    payload["dataset"]["local_csv_path"] = str(csv_path)
    payload["backtest"]["years_test"] = 0
    payload["backtest"]["validation_days"] = 14
    payload["backtest"]["rolling_window_days"] = 14
    payload["fuel"] = {
        "enabled": True,
        "source_path": str(fuel_path),
        "date_col": "date",
        "drop_initial_missing": True,
        "columns": {"ng_fut_close_prior": "ng_fut_close_ffill"},
    }
    payload["features"]["future_exog"] = [
        column for column in payload["features"]["future_exog"] if not str(column).startswith("ng_")
    ]
    payload["features"]["future_exog"].append("ng_fut_close_prior")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    config = load_config(config_path)

    def _fake_weather(cfg, ds_index, raw_dir):
        del cfg, raw_dir
        return pd.DataFrame(
            {
                "ds": pd.to_datetime(ds_index, utc=False),
                "weather_temp_mean": [1.0] * len(ds_index),
                "weather_temp_spread": [2.0] * len(ds_index),
                "weather_apparent_temp_mean": [0.5] * len(ds_index),
                "weather_wind_speed_mean": [3.0] * len(ds_index),
                "weather_cloud_cover_mean": [75.0] * len(ds_index),
                "weather_precip_area_fraction": [0.25] * len(ds_index),
            }
        )

    result = prepare_dataset(config, tmp_path / "raw", weather_builder=_fake_weather)

    assert result.prepared.panel_df["ds"].min() == pd.Timestamp("2024-01-03 00:00:00")
    assert result.prepared.feature_df["ng_fut_close_prior"].iloc[:24].eq(100.0).all()


def test_prepare_dataset_keeps_panel_start_when_prior_fuel_data_exists(tmp_path: Path) -> None:
    csv_path = _write_weather_ready_csv(tmp_path / "raw" / "weather_ready.csv")
    fuel_path = tmp_path / "raw" / "fuel" / "natural_gas.csv"
    fuel_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2023-12-29", "2024-01-01", "2024-01-02"]),
            "ng_fut_close_ffill": [100.0, 110.0, 121.0],
        }
    ).to_csv(fuel_path, index=False)

    payload = yaml.safe_load(Path("configs/pjm_day_ahead_current_processed.yaml").read_text(encoding="utf-8"))
    payload["project"]["root_override"] = str(tmp_path / "run")
    payload["dataset"]["local_csv_path"] = str(csv_path)
    payload["backtest"]["years_test"] = 0
    payload["backtest"]["validation_days"] = 14
    payload["backtest"]["rolling_window_days"] = 14
    payload["fuel"] = {
        "enabled": True,
        "source_path": str(fuel_path),
        "date_col": "date",
        "columns": {"ng_fut_close_prior": "ng_fut_close_ffill"},
    }
    payload["features"]["future_exog"] = [
        column for column in payload["features"]["future_exog"] if not str(column).startswith("ng_")
    ]
    payload["features"]["future_exog"].append("ng_fut_close_prior")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    config = load_config(config_path)

    def _fake_weather(cfg, ds_index, raw_dir):
        del cfg, raw_dir
        return pd.DataFrame(
            {
                "ds": pd.to_datetime(ds_index, utc=False),
                "weather_temp_mean": [1.0] * len(ds_index),
                "weather_temp_spread": [2.0] * len(ds_index),
                "weather_apparent_temp_mean": [0.5] * len(ds_index),
                "weather_wind_speed_mean": [3.0] * len(ds_index),
                "weather_cloud_cover_mean": [75.0] * len(ds_index),
                "weather_precip_area_fraction": [0.25] * len(ds_index),
            }
        )

    result = prepare_dataset(config, tmp_path / "raw", weather_builder=_fake_weather)

    assert result.prepared.panel_df["ds"].min() == pd.Timestamp("2024-01-01 00:00:00")
    assert result.prepared.feature_df["ng_fut_close_prior"].iloc[:24].eq(100.0).all()


def test_prepare_dataset_rejects_weather_frames_with_missing_hours(tmp_path: Path) -> None:
    csv_path = _write_weather_ready_csv(tmp_path / "raw" / "weather_ready.csv")
    config = load_config(_write_config(tmp_path, csv_path))

    def _bad_weather(cfg, ds_index, raw_dir):
        del cfg, raw_dir
        ds_values = pd.Index(pd.to_datetime(ds_index, utc=False))
        return pd.DataFrame(
            {
                "ds": ds_values[:-1],
                "weather_temp_mean": [1.0] * (len(ds_values) - 1),
                "weather_temp_spread": [2.0] * (len(ds_values) - 1),
                "weather_apparent_temp_mean": [0.5] * (len(ds_values) - 1),
                "weather_wind_speed_mean": [3.0] * (len(ds_values) - 1),
                "weather_cloud_cover_mean": [75.0] * (len(ds_values) - 1),
                "weather_precip_area_fraction": [0.25] * (len(ds_values) - 1),
            }
        )

    try:
        prepare_dataset(config, tmp_path / "raw", weather_builder=_bad_weather)
    except ValueError as exc:
        assert "align exactly" in str(exc)
    else:
        raise AssertionError("Expected prepare_dataset to reject misaligned weather data.")
