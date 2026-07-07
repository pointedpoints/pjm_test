from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.eu_ets_forecast_protocol import horizon_safe_training_frame, target_column_for_horizon


DEFAULT_INPUT = Path("data/processed/eu_ets/eua_futures_stooq_ck_f_auction_supervised_h5_model_ready_2019_2026.csv")
DEFAULT_OUTPUT_DIR = Path("artifacts_experiments/eu_ets_path_quantile_preflight_audit")
DEFAULT_HORIZONS = (1, 2, 3, 4, 5)
DEFAULT_EVALUATION_SPLITS = ("validation", "test")
PROTOCOL_COLUMNS = {"unique_id", "ds", "split", "y"}
ALLOWED_KNOWN_FUTURE_PREFIXES = (
    "futr_auction_h",
    "futr_auction_volume_h",
)
ALLOWED_KNOWN_FUTURE_COLUMNS = {
    "futr_auction_count_next5",
    "futr_auction_volume_next5_tco2",
    "has_next_auction_within5",
    "days_to_next_auction_trading_within5",
}
SUSPICIOUS_FUTURE_TOKENS = ("future", "futr")
SUSPICIOUS_UNKNOWN_TOKENS = ("price", "cover", "bid", "amount", "clearing")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the EUA 5-day path quantile forecasting protocol.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--features", nargs="*", default=[])
    parser.add_argument("--horizons", type=int, nargs="*", default=list(DEFAULT_HORIZONS))
    parser.add_argument("--splits", nargs="*", default=list(DEFAULT_EVALUATION_SPLITS))
    parser.add_argument("--train-window-rows", type=int, default=400)
    parser.add_argument("--min-train-rows", type=int, default=100)
    return parser.parse_args()


def build_preflight_report(
    frame: pd.DataFrame,
    *,
    feature_columns: Iterable[str] | None,
    horizons: Iterable[int],
    train_window_rows: int,
    min_train_rows: int,
    evaluation_splits: Iterable[str] = DEFAULT_EVALUATION_SPLITS,
) -> dict[str, Any]:
    data = _normalise_frame(frame)
    features = infer_feature_columns(data) if feature_columns is None else list(dict.fromkeys(str(column) for column in feature_columns))
    horizon_values = _normalise_horizons(horizons)
    split_values = [str(value) for value in evaluation_splits]

    feature_audit = audit_features(data, features)
    usable_features = feature_audit.loc[feature_audit["status"].ne("missing"), "feature"].tolist()
    horizon_audit = audit_horizons(
        data,
        features=usable_features,
        horizons=horizon_values,
        splits=split_values,
        train_window_rows=int(train_window_rows),
        min_train_rows=int(min_train_rows),
    )
    warnings = feature_audit.loc[feature_audit["status"].eq("suspicious_future_leakage"), "feature"].tolist()
    return {
        "dataset": audit_dataset(data),
        "horizon_audit": horizon_audit,
        "feature_audit": feature_audit,
        "warnings": warnings,
        "config": {
            "features": features,
            "horizons": horizon_values,
            "evaluation_splits": split_values,
            "train_window_rows": int(train_window_rows),
            "min_train_rows": int(min_train_rows),
        },
    }


def audit_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    split_counts = frame["split"].astype(str).value_counts().sort_index().to_dict() if "split" in frame.columns else {}
    duplicate_ds_count = int(frame["ds"].duplicated().sum()) if "ds" in frame.columns else 0
    return {
        "rows": int(len(frame)),
        "date_min": _date_string(frame["ds"].min()) if "ds" in frame.columns and not frame.empty else None,
        "date_max": _date_string(frame["ds"].max()) if "ds" in frame.columns and not frame.empty else None,
        "split_counts": {str(key): int(value) for key, value in split_counts.items()},
        "duplicate_ds_count": duplicate_ds_count,
        "missing_y": int(frame["y"].isna().sum()) if "y" in frame.columns else None,
    }


def infer_feature_columns(frame: pd.DataFrame) -> list[str]:
    features: list[str] = []
    for column in frame.columns:
        name = str(column)
        lower = name.lower()
        if lower in PROTOCOL_COLUMNS or lower.startswith("y_h"):
            continue
        features.append(name)
    return features


def audit_features(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    columns = set(frame.columns)
    for feature in features:
        rows.append(
            {
                "feature": feature,
                "present": feature in columns,
                "status": classify_feature(feature, columns),
                "missing_values": int(frame[feature].isna().sum()) if feature in columns else None,
            }
        )
    return pd.DataFrame(rows, columns=["feature", "present", "status", "missing_values"])


def classify_feature(feature: str, columns: set[str]) -> str:
    if feature not in columns:
        return "missing"
    lower = feature.lower()
    if lower.startswith("y_h"):
        return "target_leakage"
    if lower in ALLOWED_KNOWN_FUTURE_COLUMNS or any(lower.startswith(prefix) for prefix in ALLOWED_KNOWN_FUTURE_PREFIXES):
        return "allowed_known_future"
    if any(token in lower for token in SUSPICIOUS_FUTURE_TOKENS) and any(
        token in lower for token in SUSPICIOUS_UNKNOWN_TOKENS
    ):
        return "suspicious_future_leakage"
    return "available"


def audit_horizons(
    frame: pd.DataFrame,
    *,
    features: list[str],
    horizons: list[int],
    splits: list[str],
    train_window_rows: int,
    min_train_rows: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for split in splits:
        split_rows = frame.loc[frame["split"].astype(str).eq(split)] if "split" in frame.columns else frame.iloc[:0]
        for horizon in horizons:
            target_column = target_column_for_horizon(horizon)
            safe_train_rows: list[int] = []
            target_available = 0
            min_train_ready = 0
            missing_target_column = target_column not in frame.columns
            for origin_index, origin_row in split_rows.iterrows():
                if missing_target_column or pd.isna(origin_row.get(target_column)):
                    continue
                target_available += 1
                train_frame = horizon_safe_training_frame(
                    frame,
                    origin_index=int(origin_index),
                    horizon=int(horizon),
                    train_window_rows=int(train_window_rows),
                )
                required = ["y", target_column, *features]
                existing_required = [column for column in required if column in train_frame.columns]
                train_ready = train_frame.dropna(subset=existing_required)
                ready_rows = int(len(train_ready))
                safe_train_rows.append(ready_rows)
                if ready_rows >= min_train_rows:
                    min_train_ready += 1
            rows.append(
                {
                    "split": split,
                    "horizon": int(horizon),
                    "target_column": target_column,
                    "origins": int(len(split_rows)),
                    "target_available_origins": int(target_available),
                    "target_missing_origins": int(len(split_rows) - target_available),
                    "missing_target_column": bool(missing_target_column),
                    "min_safe_train_rows": int(min(safe_train_rows)) if safe_train_rows else 0,
                    "max_safe_train_rows": int(max(safe_train_rows)) if safe_train_rows else 0,
                    "mean_safe_train_rows": float(np.mean(safe_train_rows)) if safe_train_rows else 0.0,
                    "min_train_ready_origins": int(min_train_ready),
                    "min_train_rows": int(min_train_rows),
                    "train_window_rows": int(train_window_rows),
                }
            )
    return pd.DataFrame(rows)


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    report["horizon_audit"].to_csv(output_dir / "horizon_audit.csv", index=False)
    report["feature_audit"].to_csv(output_dir / "feature_audit.csv", index=False)
    pd.DataFrame([report["dataset"]]).to_csv(output_dir / "dataset_audit_table.csv", index=False)
    payload = {
        "dataset": report["dataset"],
        "horizon_audit": report["horizon_audit"].to_dict(orient="records"),
        "feature_audit": report["feature_audit"].to_dict(orient="records"),
        "warnings": report["warnings"],
        "config": report["config"],
    }
    (output_dir / "preflight_report.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")
    (output_dir / "preflight_report.md").write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    dataset = report["dataset"]
    lines = [
        "# EU ETS Path Quantile Preflight Audit",
        "",
        "## Dataset",
        "",
        f"- Rows: {dataset['rows']}",
        f"- Date range: {dataset['date_min']} to {dataset['date_max']}",
        f"- Duplicate ds rows: {dataset['duplicate_ds_count']}",
        f"- Missing y rows: {dataset['missing_y']}",
        "",
        "## Warnings",
        "",
    ]
    if report["warnings"]:
        lines.extend(f"- {warning}" for warning in report["warnings"])
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- dataset_audit_table.csv",
            "- horizon_audit.csv",
            "- feature_audit.csv",
        ]
    )
    return "\n".join(lines) + "\n"


def _normalise_frame(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if "ds" not in data.columns:
        raise ValueError("Input frame must contain a ds column.")
    if "split" not in data.columns:
        raise ValueError("Input frame must contain a split column.")
    if "y" not in data.columns:
        raise ValueError("Input frame must contain a y column.")
    data["ds"] = pd.to_datetime(data["ds"], utc=False)
    return data.sort_values("ds").reset_index(drop=True)


def _normalise_horizons(horizons: Iterable[int]) -> list[int]:
    values = sorted({int(value) for value in horizons})
    if not values or any(value < 1 for value in values):
        raise ValueError(f"horizons must be positive integers, got {values!r}.")
    return values


def _date_string(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return pd.Timestamp(value).date().isoformat()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input, parse_dates=["ds"])
    report = build_preflight_report(
        frame,
        feature_columns=args.features or None,
        horizons=args.horizons,
        train_window_rows=int(args.train_window_rows),
        min_train_rows=int(args.min_train_rows),
        evaluation_splits=args.splits,
    )
    write_report(report, args.output_dir)
    print(f"written {args.output_dir}")


if __name__ == "__main__":
    main()
