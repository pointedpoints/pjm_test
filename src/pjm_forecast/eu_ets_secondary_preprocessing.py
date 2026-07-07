from __future__ import annotations

import json
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd


UNIQUE_ID = "EU_ETS_EUA_SECONDARY_ICE_CLOSEST_DEC_PROXY"
STOOQ_FUTURES_UNIQUE_ID = "EU_ETS_EUA_FUTURES_STOOQ_CK_F_CONTINUOUS"

CALENDAR_COLUMNS = [
    "dayofweek_sin",
    "dayofweek_cos",
    "month_sin",
    "month_cos",
    "is_month_start",
    "is_month_end",
]

PRICE_HISTORY_COLUMNS = [
    "y_lag1",
    "y_lag5",
    "y_lag10",
    "y_return_1d_lag1",
    "y_return_5d_lag1",
    "y_roll5_mean_lag1",
    "y_roll5_std_lag1",
    "y_roll10_mean_lag1",
    "y_roll10_std_lag1",
    "y_roll20_mean_lag1",
    "y_roll20_std_lag1",
]

SECONDARY_MARKET_COLUMNS = [
    "origin_open",
    "origin_high",
    "origin_low",
    "origin_volume",
    "origin_open_interest",
    "origin_intraday_return",
    "origin_high_low_range",
    "origin_high_low_pct",
    "origin_volume_log1p",
    "origin_open_interest_log1p",
    "origin_volume_return_1d",
    "origin_open_interest_return_1d",
]

HIST_EXOG_COLUMNS = [
    "auction_today",
    "auction_events",
    "auction_price_vwap_today",
    "auction_volume_today_tco2",
    "auction_cover_ratio_today",
    "last_auction_price_vwap",
    "last_auction_volume_tco2",
    "last_auction_cover_ratio",
    "days_since_last_auction_calendar",
    "days_since_last_auction_trading",
    "auction_count_roll5",
    "auction_volume_roll5_tco2",
    "auction_price_vwap_roll5_mean",
    "auction_cover_ratio_roll5_mean",
]

FUTR_EXOG_COLUMNS = [
    "dayofweek_sin",
    "dayofweek_cos",
    "month_sin",
    "month_cos",
    "is_month_start",
    "is_month_end",
    "futr_auction_h1",
    "futr_auction_h2",
    "futr_auction_h3",
    "futr_auction_h4",
    "futr_auction_h5",
    "futr_auction_volume_h1_tco2",
    "futr_auction_volume_h2_tco2",
    "futr_auction_volume_h3_tco2",
    "futr_auction_volume_h4_tco2",
    "futr_auction_volume_h5_tco2",
    "futr_auction_count_next5",
    "futr_auction_volume_next5_tco2",
    "has_next_auction_within5",
    "days_to_next_auction_trading_within5",
]


def build_secondary_feature_panel(secondary: pd.DataFrame, auction_daily: pd.DataFrame, *, horizon: int = 5) -> pd.DataFrame:
    secondary_frame = _clean_secondary(secondary)
    auction_frame = _clean_auction_daily(auction_daily)
    frame = secondary_frame.merge(auction_frame, on="ds", how="left")

    frame["auction_events"] = frame["auction_events"].fillna(0).astype(int)
    frame["auction_today"] = frame["auction_events"].gt(0).astype(int)
    for column in ["auction_price_vwap_today", "auction_volume_today_tco2", "auction_cover_ratio_today"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    _add_calendar_features(frame)
    _add_price_history_features(frame)
    _add_secondary_market_features(frame)
    _add_realized_auction_state(frame)
    _add_future_auction_schedule(frame, horizon=horizon)
    for step in range(1, horizon + 1):
        frame[f"y_h{step}"] = frame["y"].shift(-step)
    return frame


def build_supervised_h5_frame(panel: pd.DataFrame, *, horizon: int = 5, min_history_rows: int = 20) -> pd.DataFrame:
    frame = _fill_model_ready_values(panel.copy(), horizon=horizon)
    target_columns = [f"y_h{step}" for step in range(1, horizon + 1)]
    columns = [
        "unique_id",
        "ds",
        "split",
        "y",
        *target_columns,
        *CALENDAR_COLUMNS,
        *PRICE_HISTORY_COLUMNS,
        *_available_columns(frame, SECONDARY_MARKET_COLUMNS),
        *HIST_EXOG_COLUMNS,
        *_available_columns(frame, [column for column in FUTR_EXOG_COLUMNS if column not in CALENDAR_COLUMNS]),
    ]
    frame["_row_number"] = np.arange(len(frame))
    ready = frame.loc[:, columns + ["_row_number"]].dropna().copy()
    ready = ready[ready["_row_number"] >= min_history_rows].drop(columns="_row_number")
    return ready.reset_index(drop=True)


def build_neuralforecast_frame(panel: pd.DataFrame, *, horizon: int = 5) -> pd.DataFrame:
    frame = _fill_model_ready_values(panel.copy(), horizon=horizon)
    columns = [
        "unique_id",
        "ds",
        "y",
        "split",
        *_available_columns(frame, SECONDARY_MARKET_COLUMNS),
        *HIST_EXOG_COLUMNS,
        *_available_columns(frame, FUTR_EXOG_COLUMNS),
    ]
    ready = frame.loc[:, columns].dropna().reset_index(drop=True)
    return ready


def load_stooq_ck_f_target(path: Path | str) -> pd.DataFrame:
    """Load the Stooq CK.F HTML-scraped OHLCV file as an after-close target frame."""
    source_path = Path(path)
    frame = pd.read_csv(source_path)
    if "date" in frame.columns:
        ds = pd.to_datetime(frame["date"], utc=False).dt.normalize()
    elif "Date" in frame.columns:
        ds = pd.to_datetime(frame["Date"], utc=False).dt.normalize()
    else:
        raise ValueError("Stooq CK.F input is missing date/Date column")

    column_map = {
        "open": ("open", "Open"),
        "high": ("high", "High"),
        "low": ("low", "Low"),
        "close": ("close", "Close"),
        "volume": ("volume", "Volume"),
        "open_interest": ("open_interest", "OpenInterest"),
        "change": ("change", "Change"),
        "change_pct": ("change_pct", "ChangePct"),
    }
    output = pd.DataFrame({"unique_id": STOOQ_FUTURES_UNIQUE_ID, "ds": ds})
    for canonical, candidates in column_map.items():
        source_column = _first_optional_present(frame, list(candidates))
        if source_column is not None:
            series = frame[source_column].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False)
            output[canonical] = pd.to_numeric(series, errors="coerce")
            if canonical == "change_pct" and output[canonical].abs().max(skipna=True) > 1.0:
                output[canonical] = output[canonical] / 100.0
    _require_columns(output, ["ds", "close"], "Stooq CK.F target")
    output["y"] = output["close"]
    output["split"] = _assign_default_split(output["ds"])
    output = output.sort_values("ds").reset_index(drop=True)
    if output["ds"].duplicated().any():
        raise ValueError("Stooq CK.F target contains duplicate ds values")
    if output[["ds", "y", "open", "high", "low", "volume", "open_interest"]].isna().any().any():
        raise ValueError("Stooq CK.F target contains missing OHLCV values")
    return output


def prepare_secondary_datasets(
    *,
    secondary_input: Path | str,
    auction_daily_input: Path | str,
    output_dir: Path | str,
    horizon: int = 5,
    min_history_rows: int = 20,
) -> dict[str, Path]:
    secondary_path = Path(secondary_input)
    auction_path = Path(auction_daily_input)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    secondary = pd.read_csv(secondary_path)
    auction_daily = pd.read_csv(auction_path)
    panel = build_secondary_feature_panel(secondary, auction_daily, horizon=horizon)
    supervised = build_supervised_h5_frame(panel, horizon=horizon, min_history_rows=min_history_rows)
    neural = build_neuralforecast_frame(panel, horizon=horizon)

    outputs = {
        "feature_panel": output_path / "eua_secondary_auction_feature_panel_2019_2026.csv",
        "supervised_h5_model_ready": output_path / "eua_secondary_auction_supervised_h5_model_ready_2019_2026.csv",
        "neuralforecast_model_ready": output_path / "eua_secondary_neuralforecast_auction_exog_model_ready_2019_2026.csv",
        "manifest": output_path / "carbon_dataset_manifest_2019_2026.json",
    }
    panel.to_csv(outputs["feature_panel"], index=False)
    supervised.to_csv(outputs["supervised_h5_model_ready"], index=False)
    neural.to_csv(outputs["neuralforecast_model_ready"], index=False)
    outputs["manifest"].write_text(
        json.dumps(
            _manifest(
                secondary_path=secondary_path,
                auction_path=auction_path,
                outputs=outputs,
                panel=panel,
                supervised=supervised,
                neural=neural,
                horizon=horizon,
            ),
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )
    return outputs


def prepare_stooq_futures_datasets(
    *,
    stooq_input: Path | str,
    auction_daily_input: Path | str,
    output_dir: Path | str,
    horizon: int = 5,
    min_history_rows: int = 20,
) -> dict[str, Path]:
    target = load_stooq_ck_f_target(stooq_input)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    target_path = output_path / "eua_futures_stooq_ck_f_daily_target_2019_2026.csv"
    target.to_csv(target_path, index=False)

    outputs = prepare_secondary_datasets(
        secondary_input=target_path,
        auction_daily_input=auction_daily_input,
        output_dir=output_path,
        horizon=horizon,
        min_history_rows=min_history_rows,
    )
    renamed = {
        "target": target_path,
        "feature_panel": output_path / "eua_futures_stooq_ck_f_auction_feature_panel_2019_2026.csv",
        "supervised_h5_model_ready": output_path / "eua_futures_stooq_ck_f_auction_supervised_h5_model_ready_2019_2026.csv",
        "neuralforecast_model_ready": output_path / "eua_futures_stooq_ck_f_neuralforecast_auction_exog_model_ready_2019_2026.csv",
        "manifest": output_path / "eua_futures_stooq_ck_f_dataset_manifest_2019_2026.json",
    }
    for key, path in renamed.items():
        if key == "target":
            continue
        outputs[key].replace(path)
    manifest = json.loads(renamed["manifest"].read_text(encoding="utf-8"))
    manifest["source_files"]["stooq_futures"] = str(Path(stooq_input))
    manifest["protocol"]["target"] = "Stooq CK.F continuous EUA futures close"
    manifest["protocol"]["forecast_origin"] = "day t after ICE EUA futures close"
    manifest["protocol"]["same_day_ohlcv"] = "day-t OHLCV is allowed as historical information for t+1..t+5"
    manifest["column_groups"]["secondary_market"] = SECONDARY_MARKET_COLUMNS
    renamed["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return renamed


def _clean_secondary(secondary: pd.DataFrame) -> pd.DataFrame:
    required = ["ds", "y"]
    _require_columns(secondary, required, "secondary target")
    frame = secondary.copy()
    frame["ds"] = pd.to_datetime(frame["ds"], utc=False).dt.normalize()
    frame["y"] = pd.to_numeric(frame["y"], errors="coerce")
    if frame[["ds", "y"]].isna().any().any():
        raise ValueError("secondary target contains missing ds or y values")
    if frame["ds"].duplicated().any():
        raise ValueError("secondary target contains duplicate ds values")

    if "split" in frame.columns:
        split = frame["split"].astype(str)
    elif "split_suggestion" in frame.columns:
        split = frame["split_suggestion"].astype(str)
    else:
        split = _assign_default_split(frame["ds"])

    if "unique_id" in frame.columns and frame["unique_id"].astype(str).eq(STOOQ_FUTURES_UNIQUE_ID).any():
        unique_id = frame["unique_id"].astype(str)
    else:
        unique_id = UNIQUE_ID
    cleaned = pd.DataFrame({"unique_id": unique_id, "ds": frame["ds"], "y": frame["y"].astype(float), "split": split})
    for source, target in [
        ("open", "origin_open"),
        ("high", "origin_high"),
        ("low", "origin_low"),
        ("volume", "origin_volume"),
        ("open_interest", "origin_open_interest"),
    ]:
        if source in frame.columns:
            cleaned[target] = pd.to_numeric(frame[source], errors="coerce")
    return cleaned.sort_values("ds").reset_index(drop=True)


def _add_secondary_market_features(frame: pd.DataFrame) -> None:
    if not {"origin_open", "origin_high", "origin_low"} <= set(frame.columns):
        return
    frame["origin_intraday_return"] = frame["y"] / frame["origin_open"] - 1.0
    frame["origin_high_low_range"] = frame["origin_high"] - frame["origin_low"]
    frame["origin_high_low_pct"] = frame["origin_high_low_range"] / frame["y"].replace(0.0, np.nan)
    if "origin_volume" in frame.columns:
        frame["origin_volume_log1p"] = np.log1p(frame["origin_volume"].clip(lower=0.0))
        frame["origin_volume_return_1d"] = _finite_pct_change(frame["origin_volume"])
    if "origin_open_interest" in frame.columns:
        frame["origin_open_interest_log1p"] = np.log1p(frame["origin_open_interest"].clip(lower=0.0))
        frame["origin_open_interest_return_1d"] = _finite_pct_change(frame["origin_open_interest"])


def _finite_pct_change(series: pd.Series) -> pd.Series:
    return series.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def _clean_auction_daily(auction_daily: pd.DataFrame) -> pd.DataFrame:
    if auction_daily.empty:
        return pd.DataFrame(
            columns=["ds", "auction_events", "auction_price_vwap_today", "auction_volume_today_tco2", "auction_cover_ratio_today"]
        )
    _require_columns(auction_daily, ["ds"], "auction daily")
    frame = auction_daily.copy()
    frame["ds"] = pd.to_datetime(frame["ds"], utc=False).dt.normalize()
    if frame["ds"].duplicated().any():
        raise ValueError("auction daily contains duplicate ds values")

    price_column = _first_present(
        frame,
        ["auction_price_vwap_eur_per_tco2", "auction_price_eur_per_tco2", "y"],
        "auction daily price",
    )
    volume_column = _first_present(frame, ["auction_volume_tco2"], "auction daily volume")
    events_column = "auction_events" if "auction_events" in frame.columns else "auction_event_count"
    if events_column not in frame.columns:
        frame["auction_events"] = 1
        events_column = "auction_events"

    if "cover_ratio" in frame.columns:
        cover = pd.to_numeric(frame["cover_ratio"], errors="coerce")
    elif "bid_cover_ratio" in frame.columns:
        cover = pd.to_numeric(frame["bid_cover_ratio"], errors="coerce")
    elif {"total_amount_of_bids_tco2", volume_column} <= set(frame.columns):
        cover = pd.to_numeric(frame["total_amount_of_bids_tco2"], errors="coerce") / pd.to_numeric(
            frame[volume_column], errors="coerce"
        )
    else:
        cover = pd.Series(np.nan, index=frame.index)

    cleaned = pd.DataFrame(
        {
            "ds": frame["ds"],
            "auction_events": pd.to_numeric(frame[events_column], errors="coerce"),
            "auction_price_vwap_today": pd.to_numeric(frame[price_column], errors="coerce"),
            "auction_volume_today_tco2": pd.to_numeric(frame[volume_column], errors="coerce"),
            "auction_cover_ratio_today": cover,
        }
    )
    return cleaned.sort_values("ds").reset_index(drop=True)


def _add_calendar_features(frame: pd.DataFrame) -> None:
    day_of_week = frame["ds"].dt.dayofweek
    month = frame["ds"].dt.month
    frame["dayofweek_sin"] = np.sin(2.0 * pi * day_of_week / 7.0)
    frame["dayofweek_cos"] = np.cos(2.0 * pi * day_of_week / 7.0)
    frame["month_sin"] = np.sin(2.0 * pi * month / 12.0)
    frame["month_cos"] = np.cos(2.0 * pi * month / 12.0)
    frame["is_month_start"] = frame["ds"].dt.is_month_start.astype(int)
    frame["is_month_end"] = frame["ds"].dt.is_month_end.astype(int)


def _add_price_history_features(frame: pd.DataFrame) -> None:
    frame["y_lag1"] = frame["y"].shift(1)
    frame["y_lag5"] = frame["y"].shift(5)
    frame["y_lag10"] = frame["y"].shift(10)
    frame["y_return_1d_lag1"] = frame["y"].pct_change(fill_method=None).shift(1)
    frame["y_return_5d_lag1"] = frame["y"].pct_change(5, fill_method=None).shift(1)
    shifted = frame["y"].shift(1)
    for window in (5, 10, 20):
        frame[f"y_roll{window}_mean_lag1"] = shifted.rolling(window=window, min_periods=window).mean()
        frame[f"y_roll{window}_std_lag1"] = shifted.rolling(window=window, min_periods=window).std()


def _add_realized_auction_state(frame: pd.DataFrame) -> None:
    has_auction = frame["auction_today"].eq(1)
    auction_price = frame["auction_price_vwap_today"].where(has_auction)
    auction_volume = frame["auction_volume_today_tco2"].where(has_auction)
    auction_cover = frame["auction_cover_ratio_today"].where(has_auction)

    frame["last_auction_price_vwap"] = auction_price.ffill()
    frame["last_auction_volume_tco2"] = auction_volume.ffill()
    frame["last_auction_cover_ratio"] = auction_cover.ffill()

    last_auction_ds = frame["ds"].where(has_auction).ffill()
    frame["days_since_last_auction_calendar"] = (frame["ds"] - last_auction_ds).dt.days
    last_auction_index = pd.Series(np.where(has_auction, np.arange(len(frame)), np.nan), index=frame.index).ffill()
    frame["days_since_last_auction_trading"] = np.arange(len(frame)) - last_auction_index

    frame["auction_count_roll5"] = frame["auction_today"].rolling(window=5, min_periods=1).sum()
    frame["auction_volume_roll5_tco2"] = frame["auction_volume_today_tco2"].rolling(window=5, min_periods=1).sum()
    frame["auction_price_vwap_roll5_mean"] = auction_price.rolling(window=5, min_periods=1).mean()
    frame["auction_cover_ratio_roll5_mean"] = auction_cover.rolling(window=5, min_periods=1).mean()


def _add_future_auction_schedule(frame: pd.DataFrame, *, horizon: int) -> None:
    future_flags = []
    future_volumes = []
    for step in range(1, horizon + 1):
        flag_column = f"futr_auction_h{step}"
        volume_column = f"futr_auction_volume_h{step}_tco2"
        frame[flag_column] = frame["auction_today"].shift(-step).fillna(0).astype(int)
        frame[volume_column] = frame["auction_volume_today_tco2"].shift(-step).fillna(0.0)
        future_flags.append(flag_column)
        future_volumes.append(volume_column)

    frame["futr_auction_count_next5"] = frame[future_flags].sum(axis=1)
    frame["futr_auction_volume_next5_tco2"] = frame[future_volumes].sum(axis=1)
    frame["has_next_auction_within5"] = frame["futr_auction_count_next5"].gt(0).astype(int)
    next_days = []
    for _, row in frame[future_flags].iterrows():
        positions = [position + 1 for position, value in enumerate(row.tolist()) if int(value) == 1]
        next_days.append(float(positions[0]) if positions else np.nan)
    frame["days_to_next_auction_trading_within5"] = next_days


def _fill_model_ready_values(frame: pd.DataFrame, *, horizon: int) -> pd.DataFrame:
    frame["days_to_next_auction_trading_within5"] = frame["days_to_next_auction_trading_within5"].fillna(float(horizon + 1))
    for step in range(1, horizon + 1):
        frame[f"futr_auction_h{step}"] = frame[f"futr_auction_h{step}"].fillna(0).astype(int)
        frame[f"futr_auction_volume_h{step}_tco2"] = frame[f"futr_auction_volume_h{step}_tco2"].fillna(0.0)
    frame["futr_auction_count_next5"] = frame["futr_auction_count_next5"].fillna(0)
    frame["futr_auction_volume_next5_tco2"] = frame["futr_auction_volume_next5_tco2"].fillna(0.0)
    frame["has_next_auction_within5"] = frame["has_next_auction_within5"].fillna(0).astype(int)
    frame["auction_price_vwap_roll5_mean"] = frame["auction_price_vwap_roll5_mean"].fillna(frame["last_auction_price_vwap"])
    frame["auction_cover_ratio_roll5_mean"] = frame["auction_cover_ratio_roll5_mean"].fillna(frame["last_auction_cover_ratio"])
    return frame


def _assign_default_split(ds: pd.Series) -> pd.Series:
    split = pd.Series("gap", index=ds.index, dtype=object)
    split[ds <= pd.Timestamp("2023-12-18")] = "train"
    split[(ds >= pd.Timestamp("2024-01-02")) & (ds <= pd.Timestamp("2024-12-16"))] = "validation"
    split[ds >= pd.Timestamp("2024-12-17")] = "test"
    return split


def _require_columns(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _first_present(frame: pd.DataFrame, columns: list[str], description: str) -> str:
    for column in columns:
        if column in frame.columns:
            return column
    raise ValueError(f"{description} column not found; tried {columns}")


def _first_optional_present(frame: pd.DataFrame, columns: list[str]) -> str | None:
    for column in columns:
        if column in frame.columns:
            return column
    return None


def _available_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [column for column in columns if column in frame.columns]


def _manifest(
    *,
    secondary_path: Path,
    auction_path: Path,
    outputs: dict[str, Path],
    panel: pd.DataFrame,
    supervised: pd.DataFrame,
    neural: pd.DataFrame,
    horizon: int,
) -> dict[str, object]:
    return {
        "source_files": {
            "secondary_target": str(secondary_path),
            "auction_daily": str(auction_path),
        },
        "outputs": {key: str(path) for key, path in outputs.items() if key != "manifest"},
        "protocol": {
            "target": "EUA secondary-market EOD price proxy / closest-December EUA futures EOD proxy",
            "forecast_origin": "day t EOD",
            "horizon": f"t+1 through t+{horizon} secondary trading days",
            "same_day_auction": "same-day auction realized features are allowed at day-t EOD",
            "future_leakage_policy": "future auction price, cover ratio, bid amount, and bid count are not used",
        },
        "rows": {
            "feature_panel": int(len(panel)),
            "supervised_h5_model_ready": int(len(supervised)),
            "neuralforecast_model_ready": int(len(neural)),
        },
        "date_ranges": {
            "feature_panel_first_ds": panel["ds"].min() if not panel.empty else None,
            "feature_panel_last_ds": panel["ds"].max() if not panel.empty else None,
            "supervised_first_ds": supervised["ds"].min() if not supervised.empty else None,
            "supervised_last_ds": supervised["ds"].max() if not supervised.empty else None,
        },
        "split_counts": {
            "feature_panel": panel["split"].value_counts().sort_index().to_dict(),
            "supervised": supervised["split"].value_counts().sort_index().to_dict(),
            "neuralforecast": neural["split"].value_counts().sort_index().to_dict(),
        },
        "column_groups": {
            "calendar": CALENDAR_COLUMNS,
            "price_history": PRICE_HISTORY_COLUMNS,
            "hist_exog": HIST_EXOG_COLUMNS,
            "futr_exog": FUTR_EXOG_COLUMNS,
            "targets_h5": [f"y_h{step}" for step in range(1, horizon + 1)],
        },
        "validation_model_ready": {
            "supervised_missing_total": int(supervised.isna().sum().sum()),
            "neuralforecast_missing_total": int(neural.isna().sum().sum()),
        },
    }
