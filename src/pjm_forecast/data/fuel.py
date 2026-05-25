from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from pjm_forecast.config import ProjectConfig


def build_fuel_feature_frame(
    config: ProjectConfig,
    expected_ds: pd.Series | pd.Index,
    raw_dir: Path,
) -> pd.DataFrame:
    fuel_cfg = config.fuel
    source_path = _resolve_source_path(config, raw_dir)
    daily = _load_daily_fuel_frame(source_path, fuel_cfg)
    daily = _add_derived_daily_features(daily, fuel_cfg)
    return align_daily_features_to_hourly_prior(
        daily,
        expected_ds=expected_ds,
        output_columns=config.fuel_output_columns(),
        require_complete=not bool(fuel_cfg.get("drop_initial_missing", False)),
    )


def _resolve_source_path(config: ProjectConfig, raw_dir: Path) -> Path:
    source = str(config.fuel.get("source_path", "")).strip()
    if not source:
        raise ValueError("fuel.enabled=true requires fuel.source_path.")
    path = Path(source)
    if path.is_absolute():
        return path
    config_path = config.resolve_path(source)
    if config_path.exists():
        return config_path
    return raw_dir / source


def _load_daily_fuel_frame(source_path: Path, fuel_cfg: dict[str, Any]) -> pd.DataFrame:
    if not source_path.exists():
        raise FileNotFoundError(f"Fuel source file not found: {source_path}")

    date_col = str(fuel_cfg.get("date_col", "date"))
    column_map = dict(fuel_cfg.get("columns", {}))
    raw_columns = [date_col, *[str(value) for value in column_map.values()]]
    frame = pd.read_csv(source_path, usecols=lambda column: column in raw_columns)
    missing = [column for column in raw_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Fuel source file is missing required columns: {missing}")

    normalized = frame.copy()
    normalized["date"] = pd.to_datetime(normalized[date_col], utc=False).dt.normalize()
    if normalized["date"].dt.tz is not None:
        raise ValueError("Fuel source dates must be timezone-naive.")
    if normalized["date"].duplicated().any():
        duplicates = normalized.loc[normalized["date"].duplicated(), "date"].dt.date.unique().tolist()
        raise ValueError(f"Fuel source contains duplicate dates: {duplicates[:5]}")

    for output_name, raw_name in column_map.items():
        normalized[str(output_name)] = pd.to_numeric(normalized[str(raw_name)], errors="coerce")

    required = ["date", *[str(name) for name in column_map]]
    normalized = normalized.loc[:, required].sort_values("date").reset_index(drop=True)
    normalized[[str(name) for name in column_map]] = normalized[[str(name) for name in column_map]].ffill()
    return normalized


def _add_derived_daily_features(daily: pd.DataFrame, fuel_cfg: dict[str, Any]) -> pd.DataFrame:
    enriched = daily.copy()
    raw_to_output = {str(raw): str(output) for output, raw in dict(fuel_cfg.get("columns", {})).items()}

    for spec in fuel_cfg.get("derived_features", []) or []:
        kind = str(spec.get("kind", ""))
        source = raw_to_output.get(str(spec.get("source", "")), str(spec.get("source", "")))
        name = str(spec.get("name", ""))
        if not name:
            raise ValueError("fuel.derived_features entries require a non-empty name.")
        if source not in enriched.columns:
            raise ValueError(f"Fuel derived feature source {source!r} is unavailable for {name!r}.")

        if kind == "pct_change":
            periods = int(spec.get("periods", 1))
            if periods <= 0:
                raise ValueError(f"Fuel pct_change periods must be positive for {name!r}.")
            enriched[name] = enriched[source].pct_change(periods=periods).fillna(0.0)
            continue
        if kind == "difference":
            periods = int(spec.get("periods", 1))
            if periods <= 0:
                raise ValueError(f"Fuel difference periods must be positive for {name!r}.")
            enriched[name] = enriched[source].diff(periods=periods).fillna(0.0)
            continue
        if kind == "rolling_std_pct_change":
            periods = int(spec.get("periods", 1))
            window = int(spec.get("window", 20))
            min_periods = int(spec.get("min_periods", min(window, 5)))
            if periods <= 0 or window <= 0 or min_periods <= 0:
                raise ValueError(f"Fuel rolling_std_pct_change parameters must be positive for {name!r}.")
            returns = enriched[source].pct_change(periods=periods)
            enriched[name] = returns.rolling(window=window, min_periods=min_periods).std().fillna(0.0)
            continue

        raise ValueError(f"Unsupported fuel.derived_features kind={kind!r}.")

    return enriched


def align_daily_features_to_hourly_prior(
    daily: pd.DataFrame,
    *,
    expected_ds: pd.Series | pd.Index,
    output_columns: list[str],
    require_complete: bool = True,
) -> pd.DataFrame:
    required = ["date", *output_columns]
    missing = [column for column in required if column not in daily.columns]
    if missing:
        raise ValueError(f"Fuel daily frame is missing required columns: {missing}")

    ds_index = pd.Index(pd.to_datetime(expected_ds, utc=False))
    hourly = pd.DataFrame({"ds": ds_index})
    hourly["forecast_date"] = hourly["ds"].dt.normalize()
    unique_days = pd.DataFrame({"forecast_date": pd.Index(hourly["forecast_date"].drop_duplicates()).sort_values()})

    aligned_days = pd.merge_asof(
        unique_days,
        daily.loc[:, required].sort_values("date"),
        left_on="forecast_date",
        right_on="date",
        direction="backward",
        allow_exact_matches=False,
    )
    aligned = hourly.merge(aligned_days.drop(columns=["date"]), on="forecast_date", how="left")
    aligned = aligned.drop(columns=["forecast_date"])

    if require_complete and aligned[output_columns].isna().any().any():
        missing_counts = aligned[output_columns].isna().sum()
        raise ValueError(
            "Fuel features contain missing values after strict prior-day alignment. "
            f"Provide source data before the panel start date. Missing: {missing_counts[missing_counts > 0].to_dict()}"
        )
    return aligned.loc[:, ["ds", *output_columns]]
