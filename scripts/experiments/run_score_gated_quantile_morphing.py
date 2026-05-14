import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.evaluation.metrics import compute_metrics, compute_quantile_diagnostics
from pjm_forecast.prediction_contract import point_prediction_view


DEFAULT_OUTPUT_DIR = Path("artifacts_experiments/score_gated_quantile_morphing")
DEFAULT_DESKTOP_ARCHIVE = Path("/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments")
RISK_COLUMNS = ("spike_occurrence_score", "spike_magnitude_score")
THRESHOLD_QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.9)
K_GRID = (2.0, 5.0, 10.0)
COVERAGE_TARGETS = {"80": 0.80, "90": 0.90, "98": 0.98}
PHASE1_REFERENCE_SELECTED_METHOD = "uniform_morph_daily"
PHASE1_1_ABLATION_METHODS = ("uniform_morph_hourly", "uniform_morph_max_daily_hourly")
REPRESENTATIVE_METHODS = (
    "hard_switch_daily",
    "uniform_morph_daily",
    "uniform_morph_hourly",
    "uniform_morph_max_daily_hourly",
    "quantile_tiered_morph_daily",
    "quantile_tiered_morph_hourly",
    "quantile_tiered_morph_max_daily_hourly",
)
HEADLINE_METHODS = (
    "winsor_only",
    "raw_only",
    "uniform_morph_daily",
    "uniform_morph_hourly",
    "uniform_morph_max_daily_hourly",
    "oracle_morph_upper_bound",
)


Q_SCALE_TEMPLATES: dict[str, dict[str, float]] = {
    "uniform": {"all": 1.0},
    "mild_tail": {"q50": 0.25, "q80": 0.5, "q90": 0.75, "q95_plus": 0.75},
    "tail": {"q50": 0.1, "q80": 0.4, "q90": 0.7, "q95_plus": 1.0},
    "aggressive_tail": {"q50": 0.0, "q80": 0.3, "q90": 0.8, "q95_plus": 1.0},
}


@dataclass(frozen=True)
class CandidateParams:
    method: str
    gate_type: str
    day_threshold_quantile: float | None = None
    day_threshold_value: float | None = None
    hour_threshold_quantile: float | None = None
    hour_threshold_value: float | None = None
    k: float = 5.0
    q_scale_template: str = "uniform"
    hard_switch: bool = False


@dataclass(frozen=True)
class WideSelectionContext:
    ds: pd.DatetimeIndex
    quantiles: np.ndarray
    y: np.ndarray
    winsor_pred: np.ndarray
    raw_pred: np.ndarray
    hourly_risk: np.ndarray
    daily_risk_by_hour: np.ndarray
    spike_hour_mask: np.ndarray
    normal_hour_mask: np.ndarray
    day_codes: np.ndarray
    day_count: int
    daily_actual_max: np.ndarray


def require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")
    return path


def read_prediction(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    frame = pd.read_parquet(path)
    required = {"ds", "quantile", "y_pred"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")
    frame = frame.copy()
    frame["ds"] = pd.to_datetime(frame["ds"])
    frame["quantile"] = frame["quantile"].astype(float)
    if not np.isfinite(frame["y_pred"].astype(float)).all():
        raise ValueError(f"{label} contains non-finite y_pred values.")
    duplicate_count = int(frame.duplicated(["ds", "quantile"]).sum())
    if duplicate_count:
        raise ValueError(f"{label} contains duplicate ds+quantile rows: {duplicate_count}")
    return frame.sort_values(["ds", "quantile"]).reset_index(drop=True)


def read_feature_store(path: Path) -> pd.DataFrame:
    require_file(path, "raw feature store")
    frame = pd.read_parquet(path)
    required = {"ds", "y", *RISK_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Raw feature store is missing required columns: {missing}")
    frame = frame.loc[:, ["ds", "y", *RISK_COLUMNS]].copy()
    frame["ds"] = pd.to_datetime(frame["ds"])
    duplicate_count = int(frame["ds"].duplicated().sum())
    if duplicate_count:
        raise ValueError(f"Raw feature store contains duplicate ds rows: {duplicate_count}")
    if frame[["y", *RISK_COLUMNS]].isna().any().any():
        raise ValueError("Raw feature store contains missing y or score values.")
    return frame.sort_values("ds").reset_index(drop=True)


def discovery_summary(path: Path, label: str, frame: pd.DataFrame) -> dict[str, Any]:
    duplicate_count = int(frame.duplicated(["ds", "quantile"]).sum()) if "quantile" in frame.columns else 0
    quantiles = sorted(float(value) for value in frame["quantile"].dropna().unique()) if "quantile" in frame.columns else []
    return {
        "label": label,
        "path": str(path),
        "row_count": int(len(frame)),
        "unique_ds_count": int(frame["ds"].nunique()) if "ds" in frame.columns else 0,
        "date_min": str(pd.to_datetime(frame["ds"]).min()) if "ds" in frame.columns and len(frame) else None,
        "date_max": str(pd.to_datetime(frame["ds"]).max()) if "ds" in frame.columns and len(frame) else None,
        "quantiles": quantiles,
        "duplicate_ds_quantile_count": duplicate_count,
        "missing_y_pred_count": int(frame["y_pred"].isna().sum()) if "y_pred" in frame.columns else None,
        "score_columns_available": [column for column in RISK_COLUMNS if column in frame.columns],
    }


def validate_aligned_predictions(winsor: pd.DataFrame, raw: pd.DataFrame, *, label: str) -> None:
    winsor_keys = winsor.loc[:, ["ds", "quantile"]].copy()
    raw_keys = raw.loc[:, ["ds", "quantile"]].copy()
    for name, keys in [("winsor", winsor_keys), ("raw", raw_keys)]:
        duplicates = int(keys.duplicated(["ds", "quantile"]).sum())
        if duplicates:
            raise ValueError(f"{label} {name} prediction has duplicate ds+quantile rows: {duplicates}")
    if len(winsor_keys) != len(raw_keys):
        raise ValueError(
            f"{label} winsor/raw key set mismatch: row count mismatch {len(winsor_keys)} != {len(raw_keys)}"
        )
    winsor_index = pd.MultiIndex.from_frame(winsor_keys)
    raw_index = pd.MultiIndex.from_frame(raw_keys)
    if not winsor_index.equals(raw_index):
        missing_in_raw = winsor_index.difference(raw_index)
        missing_in_winsor = raw_index.difference(winsor_index)
        raise ValueError(
            f"{label} winsor/raw key set mismatch. "
            f"missing_in_raw={len(missing_in_raw)}, missing_in_winsor={len(missing_in_winsor)}"
        )
    winsor_grid = winsor.groupby("ds")["quantile"].apply(tuple)
    raw_grid = raw.groupby("ds")["quantile"].apply(tuple)
    if not winsor_grid.equals(raw_grid):
        raise ValueError(f"{label} quantile grid mismatch per ds.")


def replace_with_raw_context(predictions: pd.DataFrame, raw_context: pd.DataFrame, *, label: str) -> pd.DataFrame:
    lookup = raw_context.loc[:, ["ds", "y", *RISK_COLUMNS]].copy()
    lookup["ds"] = pd.to_datetime(lookup["ds"])
    if lookup["ds"].duplicated().any():
        raise ValueError(f"{label}: raw context has duplicate ds values.")
    output = predictions.drop(columns=["y", *RISK_COLUMNS], errors="ignore").copy()
    output["ds"] = pd.to_datetime(output["ds"])
    output = output.merge(lookup, on="ds", how="left", validate="many_to_one")
    missing = output[["y", *RISK_COLUMNS]].isna().any(axis=1)
    if bool(missing.any()):
        examples = output.loc[missing, "ds"].drop_duplicates().head(5).tolist()
        raise ValueError(f"{label}: failed to align raw y/score context. Examples: {examples}")
    return output.sort_values(["ds", "quantile"]).reset_index(drop=True)


def summarize_target_replacement(predictions: pd.DataFrame, raw_context: pd.DataFrame, *, label: str) -> dict[str, Any]:
    if "y" not in predictions.columns:
        return {"label": label, "had_original_y": False}
    lookup = raw_context.loc[:, ["ds", "y"]].rename(columns={"y": "raw_y"})
    merged = predictions.loc[:, ["ds", "y"]].drop_duplicates("ds").merge(lookup, on="ds", how="left")
    diff = (merged["y"].astype(float) - merged["raw_y"].astype(float)).abs()
    return {
        "label": label,
        "had_original_y": True,
        "mean_abs_original_y_minus_raw_y": float(diff.mean()),
        "max_abs_original_y_minus_raw_y": float(diff.max()),
        "changed_ds_count": int((diff > 1e-9).sum()),
    }


def split_validation_calib_select(validation: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = pd.Index(pd.to_datetime(validation["ds"]).dt.normalize().drop_duplicates().sort_values())
    if len(days) < 2:
        raise ValueError("Validation split requires at least two unique days.")
    split_at = len(days) // 2
    calib_days = set(days[:split_at])
    select_days = set(days[split_at:])
    timestamps = pd.to_datetime(validation["ds"]).dt.normalize()
    calib = validation.loc[timestamps.isin(calib_days)].copy()
    select = validation.loc[timestamps.isin(select_days)].copy()
    if calib.empty or select.empty:
        raise ValueError("Validation calib/select split produced an empty segment.")
    return calib.sort_values(["ds", "quantile"]).reset_index(drop=True), select.sort_values(["ds", "quantile"]).reset_index(drop=True)


def split_summary(frame: pd.DataFrame, label: str) -> dict[str, Any]:
    days = pd.to_datetime(frame["ds"]).dt.normalize()
    return {
        "label": label,
        "date_min": str(days.min()),
        "date_max": str(days.max()),
        "day_count": int(days.nunique()),
        "row_count": int(len(frame)),
    }


def point_context(frame: pd.DataFrame) -> pd.DataFrame:
    point = point_prediction_view(frame).loc[:, ["ds", "y", "y_pred", *RISK_COLUMNS]].copy()
    point["ds"] = pd.to_datetime(point["ds"])
    point["day"] = point["ds"].dt.normalize()
    return point.sort_values("ds").reset_index(drop=True)


def daily_risk_scores(frame: pd.DataFrame) -> pd.Series:
    point = point_context(frame)
    daily = point.groupby("day", sort=True).agg(
        occurrence_mean=("spike_occurrence_score", "mean"),
        magnitude_max=("spike_magnitude_score", "max"),
    )
    return daily["occurrence_mean"].astype(float) + daily["magnitude_max"].astype(float)


def hourly_risk_scores(frame: pd.DataFrame) -> pd.Series:
    point = point_context(frame)
    risk = point["spike_occurrence_score"].astype(float) + point["spike_magnitude_score"].astype(float)
    return pd.Series(risk.to_numpy(dtype=float), index=pd.DatetimeIndex(point["ds"]))


def threshold_grid_from_calib(calib: pd.DataFrame) -> dict[str, list[dict[str, float]]]:
    day_risk = daily_risk_scores(calib)
    hour_risk = hourly_risk_scores(calib)
    return {
        "day": [
            {"quantile": float(q), "value": float(day_risk.quantile(float(q)))}
            for q in THRESHOLD_QUANTILES
        ],
        "hour": [
            {"quantile": float(q), "value": float(hour_risk.quantile(float(q)))}
            for q in THRESHOLD_QUANTILES
        ],
    }


def compute_base_gate(risk: pd.Series, *, threshold: float, k: float, hard_switch: bool = False) -> pd.Series:
    risk = risk.astype(float)
    if hard_switch:
        return pd.Series(np.where(risk.to_numpy(dtype=float) >= float(threshold), 1.0, 0.0), index=risk.index)
    z = np.clip(float(k) * (risk.to_numpy(dtype=float) - float(threshold)), -60.0, 60.0)
    return pd.Series(1.0 / (1.0 + np.exp(-z)), index=risk.index)


def compute_base_gate_array(risk: np.ndarray, *, threshold: float, k: float, hard_switch: bool = False) -> np.ndarray:
    values = np.asarray(risk, dtype=float)
    if hard_switch:
        return np.where(values >= float(threshold), 1.0, 0.0)
    z = np.clip(float(k) * (values - float(threshold)), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def base_weight_for_frame(frame: pd.DataFrame, params: CandidateParams) -> pd.Series:
    point = point_context(frame)
    if params.gate_type == "daily":
        if params.day_threshold_value is None:
            raise ValueError("daily gate requires day_threshold_value.")
        daily_gate = compute_base_gate(
            daily_risk_scores(frame),
            threshold=params.day_threshold_value,
            k=params.k,
            hard_switch=params.hard_switch,
        )
        return point["day"].map(daily_gate).set_axis(pd.DatetimeIndex(point["ds"]))
    if params.gate_type == "hourly":
        if params.hour_threshold_value is None:
            raise ValueError("hourly gate requires hour_threshold_value.")
        return compute_base_gate(
            hourly_risk_scores(frame),
            threshold=params.hour_threshold_value,
            k=params.k,
            hard_switch=params.hard_switch,
        )
    if params.gate_type == "max_daily_hourly":
        if params.day_threshold_value is None or params.hour_threshold_value is None:
            raise ValueError("max_daily_hourly gate requires both day and hour thresholds.")
        daily_gate = compute_base_gate(daily_risk_scores(frame), threshold=params.day_threshold_value, k=params.k, hard_switch=params.hard_switch)
        hourly_gate = compute_base_gate(hourly_risk_scores(frame), threshold=params.hour_threshold_value, k=params.k, hard_switch=params.hard_switch)
        daily_by_hour = point["day"].map(daily_gate).set_axis(pd.DatetimeIndex(point["ds"]))
        return pd.Series(np.maximum(daily_by_hour.to_numpy(dtype=float), hourly_gate.to_numpy(dtype=float)), index=hourly_gate.index)
    if params.gate_type == "oracle_spike_day":
        daily_max = point.groupby("day", sort=True)["y"].max()
        threshold = float(daily_max.quantile(0.95))
        active = (daily_max > threshold).astype(float)
        return point["day"].map(active).set_axis(pd.DatetimeIndex(point["ds"]))
    raise ValueError(f"Unsupported gate_type: {params.gate_type!r}")


def q_scale_values(quantiles: Iterable[float], template_name: str) -> dict[float, float]:
    template = Q_SCALE_TEMPLATES[template_name]
    values: dict[float, float] = {}
    for q in sorted(float(value) for value in quantiles):
        if "all" in template:
            scale = template["all"]
        elif q <= 0.50:
            scale = template["q50"]
        elif q <= 0.80:
            scale = template["q80"]
        elif q < 0.95:
            scale = template["q90"]
        else:
            scale = template["q95_plus"]
        values[float(q)] = float(scale)
    return values


def q_scale_array(quantiles: np.ndarray, template_name: str) -> np.ndarray:
    values = q_scale_values(quantiles, template_name)
    return np.array([values[float(q)] for q in quantiles], dtype=float)


def build_morphed_prediction_frame(
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    *,
    base_weight: pd.Series,
    q_scale: dict[float, float],
    method_name: str,
    split_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    validate_aligned_predictions(winsor, raw, label=f"{split_name}/{method_name}")
    left = winsor.sort_values(["ds", "quantile"]).reset_index(drop=True).copy()
    right = raw.sort_values(["ds", "quantile"]).reset_index(drop=True).copy()
    timestamps = pd.to_datetime(left["ds"])
    base_weight = base_weight.copy()
    base_weight.index = pd.to_datetime(base_weight.index)
    mapped = timestamps.map(base_weight)
    if mapped.isna().any():
        examples = left.loc[mapped.isna(), "ds"].drop_duplicates().head(5).tolist()
        raise ValueError(f"{split_name}/{method_name}: missing weights for ds examples: {examples}")
    scales = left["quantile"].astype(float).map(lambda q: q_scale[float(q)])
    preclip_weight = mapped.astype(float).to_numpy(dtype=float) * scales.astype(float).to_numpy(dtype=float)
    weight = np.clip(preclip_weight, 0.0, 1.0)
    corrected = left.copy()
    corrected["y_pred"] = left["y_pred"].to_numpy(dtype=float) + weight * (
        right["y_pred"].to_numpy(dtype=float) - left["y_pred"].to_numpy(dtype=float)
    )
    corrected["model"] = method_name
    clip_count = int(((preclip_weight < 0.0) | (preclip_weight > 1.0)).sum())
    clip_stats = {
        "clip_count": clip_count,
        "clip_ratio": float(clip_count / len(preclip_weight)) if len(preclip_weight) else 0.0,
        "max_preclip_weight": float(np.max(preclip_weight)) if len(preclip_weight) else 0.0,
    }
    return corrected, clip_stats


def morph_predictions(
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    *,
    base_weight: pd.Series,
    q_scale: dict[float, float],
    method_name: str,
    split_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    corrected, clip_stats = build_morphed_prediction_frame(
        winsor,
        raw,
        base_weight=base_weight,
        q_scale=q_scale,
        method_name=method_name,
        split_name=split_name,
    )
    repaired, repair_stats = repair_monotonic_quantiles(corrected, method_name=method_name, split_name=split_name)
    repair_stats.update(clip_stats)
    return repaired, repair_stats


def wide_selection_context(winsor: pd.DataFrame, raw: pd.DataFrame) -> WideSelectionContext:
    validate_aligned_predictions(winsor, raw, label="wide_selection")
    winsor_sorted = winsor.sort_values(["ds", "quantile"]).reset_index(drop=True)
    raw_sorted = raw.sort_values(["ds", "quantile"]).reset_index(drop=True)
    winsor_grid = winsor_sorted.pivot(index="ds", columns="quantile", values="y_pred").sort_index(axis=1)
    raw_grid = raw_sorted.pivot(index="ds", columns="quantile", values="y_pred").sort_index(axis=1)
    if not winsor_grid.index.equals(raw_grid.index) or not winsor_grid.columns.equals(raw_grid.columns):
        raise ValueError("wide_selection winsor/raw pivot axes mismatch.")
    point = point_context(winsor_sorted).set_index("ds").reindex(winsor_grid.index)
    if point[["y", *RISK_COLUMNS]].isna().any().any():
        raise ValueError("wide_selection context has missing y or score values.")
    days = pd.DatetimeIndex(winsor_grid.index).floor("D")
    unique_days = pd.Index(days).drop_duplicates()
    day_code_map = {day: idx for idx, day in enumerate(unique_days)}
    day_codes = np.array([day_code_map[day] for day in days], dtype=int)
    y = point["y"].to_numpy(dtype=float)
    daily_actual_max = np.full(len(unique_days), -np.inf, dtype=float)
    np.maximum.at(daily_actual_max, day_codes, y)
    threshold = float(np.quantile(daily_actual_max, 0.95))
    spike_day_flags = daily_actual_max > threshold
    spike_hour_mask = spike_day_flags[day_codes]
    daily_occurrence = np.zeros(len(unique_days), dtype=float)
    daily_count = np.zeros(len(unique_days), dtype=float)
    daily_magnitude = np.full(len(unique_days), -np.inf, dtype=float)
    occurrence = point["spike_occurrence_score"].to_numpy(dtype=float)
    magnitude = point["spike_magnitude_score"].to_numpy(dtype=float)
    np.add.at(daily_occurrence, day_codes, occurrence)
    np.add.at(daily_count, day_codes, 1.0)
    np.maximum.at(daily_magnitude, day_codes, magnitude)
    daily_risk = daily_occurrence / daily_count + daily_magnitude
    return WideSelectionContext(
        ds=pd.DatetimeIndex(winsor_grid.index),
        quantiles=np.array([float(q) for q in winsor_grid.columns], dtype=float),
        y=y,
        winsor_pred=winsor_grid.to_numpy(dtype=float),
        raw_pred=raw_grid.to_numpy(dtype=float),
        hourly_risk=occurrence + magnitude,
        daily_risk_by_hour=daily_risk[day_codes],
        spike_hour_mask=spike_hour_mask.astype(bool),
        normal_hour_mask=(~spike_hour_mask).astype(bool),
        day_codes=day_codes,
        day_count=len(unique_days),
        daily_actual_max=daily_actual_max,
    )


def base_weight_for_context(context: WideSelectionContext, params: CandidateParams) -> np.ndarray:
    if params.gate_type == "daily":
        if params.day_threshold_value is None:
            raise ValueError("daily gate requires day_threshold_value.")
        return compute_base_gate_array(
            context.daily_risk_by_hour,
            threshold=params.day_threshold_value,
            k=params.k,
            hard_switch=params.hard_switch,
        )
    if params.gate_type == "hourly":
        if params.hour_threshold_value is None:
            raise ValueError("hourly gate requires hour_threshold_value.")
        return compute_base_gate_array(
            context.hourly_risk,
            threshold=params.hour_threshold_value,
            k=params.k,
            hard_switch=params.hard_switch,
        )
    if params.gate_type == "max_daily_hourly":
        if params.day_threshold_value is None or params.hour_threshold_value is None:
            raise ValueError("max_daily_hourly gate requires both day and hour thresholds.")
        daily_gate = compute_base_gate_array(context.daily_risk_by_hour, threshold=params.day_threshold_value, k=params.k, hard_switch=params.hard_switch)
        hourly_gate = compute_base_gate_array(context.hourly_risk, threshold=params.hour_threshold_value, k=params.k, hard_switch=params.hard_switch)
        return np.maximum(daily_gate, hourly_gate)
    if params.gate_type == "oracle_spike_day":
        return context.spike_hour_mask.astype(float)
    raise ValueError(f"Unsupported gate_type: {params.gate_type!r}")


def evaluate_candidate_wide(context: WideSelectionContext, params: CandidateParams) -> tuple[dict[str, float], dict[str, Any]]:
    base_weight = base_weight_for_context(context, params)
    scales = q_scale_array(context.quantiles, params.q_scale_template)
    preclip_weight = base_weight[:, None] * scales[None, :]
    weight = np.clip(preclip_weight, 0.0, 1.0)
    pred = context.winsor_pred + weight * (context.raw_pred - context.winsor_pred)
    repaired, repair_stats = repair_prediction_matrix(pred, method_name=params.method, split_name="validation_select")
    clip_count = int(((preclip_weight < 0.0) | (preclip_weight > 1.0)).sum())
    repair_stats.update(
        {
            "clip_count": clip_count,
            "clip_ratio": float(clip_count / preclip_weight.size) if preclip_weight.size else 0.0,
            "max_preclip_weight": float(np.max(preclip_weight)) if preclip_weight.size else 0.0,
        }
    )
    return selection_metrics_from_matrix(context, repaired), repair_stats


def repair_prediction_matrix(pred: np.ndarray, *, method_name: str, split_name: str) -> tuple[np.ndarray, dict[str, Any]]:
    before_diffs = np.diff(pred, axis=1)
    crossing_before = int((before_diffs < 0).any(axis=1).sum())
    repaired = np.maximum.accumulate(pred, axis=1)
    after_diffs = np.diff(repaired, axis=1)
    crossing_after = int((after_diffs < 0).any(axis=1).sum())
    delta = repaired - pred
    mask = delta > 1e-12
    sizes = delta[mask]
    affected_timestamp_count = int(mask.any(axis=1).sum())
    return repaired, {
        "method": method_name,
        "split": split_name,
        "crossing_before_count": crossing_before,
        "crossing_after_count": crossing_after,
        "repair_count": int(mask.sum()),
        "mean_repair_size": float(sizes.mean()) if sizes.size else 0.0,
        "p95_repair_size": float(np.quantile(sizes, 0.95)) if sizes.size else 0.0,
        "max_repair_size": float(sizes.max()) if sizes.size else 0.0,
        "affected_timestamp_count": affected_timestamp_count,
        "affected_quantile_count": int(mask.sum()),
    }


def selection_metrics_from_matrix(context: WideSelectionContext, pred: np.ndarray) -> dict[str, float]:
    q50_idx = quantile_index(context.quantiles, 0.50)
    q99_idx = quantile_index(context.quantiles, 0.99)
    q50 = pred[:, q50_idx]
    normal_mask = context.normal_hour_mask
    spike_mask = context.spike_hour_mask
    q99 = pred[:, q99_idx]
    daily_q50_max = np.full(context.day_count, -np.inf, dtype=float)
    daily_q99_max = np.full(context.day_count, -np.inf, dtype=float)
    np.maximum.at(daily_q50_max, context.day_codes, q50)
    np.maximum.at(daily_q99_max, context.day_codes, q99)
    q99_under = np.clip(context.daily_actual_max - daily_q99_max, 0.0, None)
    spike_day_count = int(np.unique(context.day_codes[spike_mask]).size) if spike_mask.any() else 0
    return {
        "q50_mae": float(np.mean(np.abs(context.y - q50))),
        "pinball": pinball_matrix(context.y, pred, context.quantiles),
        "coverage_80": coverage_matrix(context, pred, 0.10, 0.90),
        "coverage_90": coverage_matrix(context, pred, 0.05, 0.95),
        "coverage_98": coverage_matrix(context, pred, 0.01, 0.99),
        "normal_day_q50_mae": float(np.mean(np.abs(context.y[normal_mask] - q50[normal_mask]))) if normal_mask.any() else float("nan"),
        "normal_day_pinball": pinball_matrix(context.y[normal_mask], pred[normal_mask], context.quantiles) if normal_mask.any() else float("nan"),
        "spike_day_q50_mae": float(np.mean(np.abs(context.y[spike_mask] - q50[spike_mask]))) if spike_mask.any() else float("nan"),
        "daily_max_q50_mae": float(np.mean(np.abs(context.daily_actual_max - daily_q50_max))),
        "q99_underprediction_mean": float(np.mean(q99_under)),
        "q99_underprediction_max": float(np.max(q99_under)),
        "normal_day_count": float(context.day_count - spike_day_count),
        "spike_day_count": float(spike_day_count),
    }


def quantile_index(quantiles: np.ndarray, target: float) -> int:
    matches = np.where(np.isclose(quantiles.astype(float), float(target)))[0]
    if len(matches) == 0:
        raise ValueError(f"Required quantile {target} is missing.")
    return int(matches[0])


def coverage_matrix(context: WideSelectionContext, pred: np.ndarray, lower: float, upper: float) -> float:
    lower_idx = quantile_index(context.quantiles, lower)
    upper_idx = quantile_index(context.quantiles, upper)
    return float(((context.y >= pred[:, lower_idx]) & (context.y <= pred[:, upper_idx])).mean())


def pinball_matrix(y: np.ndarray, pred: np.ndarray, quantiles: np.ndarray) -> float:
    if len(y) == 0:
        return float("nan")
    errors = y[:, None] - pred
    losses = np.maximum(quantiles[None, :] * errors, (quantiles[None, :] - 1.0) * errors)
    return float(np.mean(losses))


def repair_monotonic_quantiles(frame: pd.DataFrame, *, method_name: str, split_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    repaired_groups: list[pd.DataFrame] = []
    crossing_before = 0
    crossing_after = 0
    repair_sizes: list[float] = []
    affected_timestamps = 0
    affected_quantiles = 0
    for _, group in frame.groupby("ds", sort=True):
        ordered = group.sort_values("quantile").copy()
        original = ordered["y_pred"].to_numpy(dtype=float)
        before_diffs = np.diff(original)
        if (before_diffs < 0).any():
            crossing_before += 1
        fixed = np.maximum.accumulate(original)
        after_diffs = np.diff(fixed)
        if (after_diffs < 0).any():
            crossing_after += 1
        delta = fixed - original
        mask = delta > 1e-12
        if mask.any():
            affected_timestamps += 1
            affected_quantiles += int(mask.sum())
            repair_sizes.extend(delta[mask].tolist())
        ordered["y_pred"] = fixed
        repaired_groups.append(ordered)
    repaired = pd.concat(repaired_groups, axis=0, ignore_index=True).sort_values(["ds", "quantile"]).reset_index(drop=True)
    sizes = np.array(repair_sizes, dtype=float)
    stats = {
        "method": method_name,
        "split": split_name,
        "crossing_before_count": int(crossing_before),
        "crossing_after_count": int(crossing_after),
        "repair_count": int(len(repair_sizes)),
        "mean_repair_size": float(sizes.mean()) if len(sizes) else 0.0,
        "p95_repair_size": float(np.quantile(sizes, 0.95)) if len(sizes) else 0.0,
        "max_repair_size": float(sizes.max()) if len(sizes) else 0.0,
        "affected_timestamp_count": int(affected_timestamps),
        "affected_quantile_count": int(affected_quantiles),
    }
    return repaired, stats


def quantile_grid(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.pivot(index="ds", columns="quantile", values="y_pred").sort_index(axis=1)


def resolve_quantile_column(columns: pd.Index, target: float) -> float | None:
    for column in columns.tolist():
        if np.isclose(float(column), target):
            return float(column)
    return None


def subset_by_days(frame: pd.DataFrame, days: set[pd.Timestamp]) -> pd.DataFrame:
    mask = pd.to_datetime(frame["ds"]).dt.normalize().isin(days)
    return frame.loc[mask].copy()


def day_sets_by_actual(frame: pd.DataFrame, *, quantile: float = 0.95) -> tuple[set[pd.Timestamp], set[pd.Timestamp], float]:
    point = point_prediction_view(frame).copy()
    point["day"] = pd.to_datetime(point["ds"]).dt.normalize()
    daily_max = point.groupby("day", sort=True)["y"].max()
    threshold = float(daily_max.quantile(float(quantile)))
    spike_days = set(daily_max[daily_max > threshold].index)
    normal_days = set(daily_max[daily_max <= threshold].index)
    return normal_days, spike_days, threshold


def pinball_or_nan(frame: pd.DataFrame) -> float:
    return float(compute_metrics(frame).get("pinball", float("nan")))


def coverage(frame: pd.DataFrame, lower: float, upper: float) -> float:
    grid = quantile_grid(frame)
    lower_col = resolve_quantile_column(grid.columns, lower)
    upper_col = resolve_quantile_column(grid.columns, upper)
    if lower_col is None or upper_col is None:
        return float("nan")
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    return float(((y >= grid[lower_col].astype(float)) & (y <= grid[upper_col].astype(float))).mean())


def daily_max_q50_mae(frame: pd.DataFrame) -> float:
    point = point_prediction_view(frame).copy()
    point["day"] = pd.to_datetime(point["ds"]).dt.normalize()
    daily = point.groupby("day", sort=True).agg(y=("y", "max"), y_pred=("y_pred", "max"))
    return float((daily["y"].astype(float) - daily["y_pred"].astype(float)).abs().mean())


def q99_underprediction(frame: pd.DataFrame) -> tuple[float, float]:
    grid = quantile_grid(frame)
    q99_col = resolve_quantile_column(grid.columns, 0.99)
    if q99_col is None:
        return float("nan"), float("nan")
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    daily = pd.DataFrame({"y": y, "q99": grid[q99_col].astype(float)})
    daily["day"] = pd.DatetimeIndex(daily.index).floor("D")
    maxima = daily.groupby("day", sort=True)[["y", "q99"]].max()
    under = (maxima["y"] - maxima["q99"]).clip(lower=0.0)
    return float(under.mean()), float(under.max())


def compute_scorecard_metrics(frame: pd.DataFrame, *, risk_frame: pd.DataFrame | None = None) -> dict[str, float]:
    diagnostics = compute_quantile_diagnostics(frame)
    normal_days, spike_days, threshold = day_sets_by_actual(frame)
    normal_frame = subset_by_days(frame, normal_days)
    spike_frame = subset_by_days(frame, spike_days)
    q99_mean, q99_max = q99_underprediction(frame)
    metrics: dict[str, float] = {
        "q50_mae": float(diagnostics.get("q50_mae", float("nan"))),
        "pinball": pinball_or_nan(frame),
        "coverage_80": float(diagnostics.get("coverage_80", float("nan"))),
        "coverage_90": float(diagnostics.get("coverage_90", float("nan"))),
        "coverage_98": float(diagnostics.get("coverage_98", float("nan"))),
        "actual_daily_max_threshold": threshold,
        "normal_day_q50_mae": float(compute_quantile_diagnostics(normal_frame).get("q50_mae", float("nan"))),
        "normal_day_pinball": pinball_or_nan(normal_frame),
        "normal_day_coverage_80": coverage(normal_frame, 0.10, 0.90),
        "normal_day_coverage_90": coverage(normal_frame, 0.05, 0.95),
        "normal_day_coverage_98": coverage(normal_frame, 0.01, 0.99),
        "spike_day_q50_mae": float(compute_quantile_diagnostics(spike_frame).get("q50_mae", float("nan"))),
        "spike_day_pinball": pinball_or_nan(spike_frame),
        "spike_day_coverage_80": coverage(spike_frame, 0.10, 0.90),
        "spike_day_coverage_90": coverage(spike_frame, 0.05, 0.95),
        "spike_day_coverage_98": coverage(spike_frame, 0.01, 0.99),
        "daily_max_q50_mae": daily_max_q50_mae(frame),
        "q99_underprediction_mean": q99_mean,
        "q99_underprediction_max": q99_max,
        "normal_day_count": float(len(normal_days)),
        "spike_day_count": float(len(spike_days)),
    }
    metrics.update(risk_layer_metrics(frame))
    return metrics


def compute_selection_metrics(frame: pd.DataFrame) -> dict[str, float]:
    normal_days, spike_days, threshold = day_sets_by_actual(frame)
    normal_frame = subset_by_days(frame, normal_days)
    spike_frame = subset_by_days(frame, spike_days)
    q99_mean, q99_max = q99_underprediction(frame)
    return {
        "q50_mae": q50_mae(frame),
        "pinball": pinball_or_nan(frame),
        "coverage_80": coverage(frame, 0.10, 0.90),
        "coverage_90": coverage(frame, 0.05, 0.95),
        "coverage_98": coverage(frame, 0.01, 0.99),
        "actual_daily_max_threshold": threshold,
        "normal_day_q50_mae": q50_mae(normal_frame),
        "normal_day_pinball": pinball_or_nan(normal_frame),
        "spike_day_q50_mae": q50_mae(spike_frame),
        "daily_max_q50_mae": daily_max_q50_mae(frame),
        "q99_underprediction_mean": q99_mean,
        "q99_underprediction_max": q99_max,
        "normal_day_count": float(len(normal_days)),
        "spike_day_count": float(len(spike_days)),
    }


def q50_mae(frame: pd.DataFrame) -> float:
    point = point_prediction_view(frame)
    return float((point["y"].astype(float) - point["y_pred"].astype(float)).abs().mean())


def risk_layer_metrics(frame: pd.DataFrame) -> dict[str, float]:
    point = point_context(frame)
    daily = point.groupby("day", sort=True).agg(
        occurrence_mean=("spike_occurrence_score", "mean"),
        magnitude_max=("spike_magnitude_score", "max"),
    )
    daily["risk"] = daily["occurrence_mean"] + daily["magnitude_max"]
    if daily["risk"].nunique() < 3:
        return {}
    labels = pd.qcut(daily["risk"], q=3, labels=["low", "mid", "high"], duplicates="drop")
    result: dict[str, float] = {}
    for label in pd.Index(labels.dropna().unique()):
        days = set(labels[labels == label].index)
        sub = subset_by_days(frame, days)
        prefix = f"{label}_score_day"
        result[f"{prefix}_q50_mae"] = float(compute_quantile_diagnostics(sub).get("q50_mae", float("nan")))
        result[f"{prefix}_pinball"] = pinball_or_nan(sub)
        result[f"{prefix}_coverage_80"] = coverage(sub, 0.10, 0.90)
        result[f"{prefix}_coverage_90"] = coverage(sub, 0.05, 0.95)
        result[f"{prefix}_coverage_98"] = coverage(sub, 0.01, 0.99)
    return result


def compute_selection_objective(
    candidate_metrics: dict[str, float],
    winsor_metrics: dict[str, float],
    *,
    tolerance_q50: float = 0.10,
    tolerance_pb_relative: float = 0.02,
    c80: float = 1.0,
    c90: float = 1.0,
    c98: float = 1.0,
    lambda_q50: float = 1.0,
    lambda_pb: float = 1.0,
) -> dict[str, float]:
    def metric(name: str, default: float = 0.0) -> float:
        value = float(candidate_metrics.get(name, default))
        return value if math.isfinite(value) else default

    def winsor_metric(name: str, default: float = 0.0) -> float:
        value = float(winsor_metrics.get(name, default))
        return value if math.isfinite(value) else default

    coverage_penalty = (
        c80 * abs(metric("coverage_80") - COVERAGE_TARGETS["80"])
        + c90 * abs(metric("coverage_90") - COVERAGE_TARGETS["90"])
        + c98 * abs(metric("coverage_98") - COVERAGE_TARGETS["98"])
    )
    normal_q50_regression = max(
        0.0,
        metric("normal_day_q50_mae") - winsor_metric("normal_day_q50_mae") - float(tolerance_q50),
    )
    pb_tolerance = abs(winsor_metric("normal_day_pinball")) * float(tolerance_pb_relative)
    normal_pinball_regression = max(
        0.0,
        metric("normal_day_pinball") - winsor_metric("normal_day_pinball") - pb_tolerance,
    )
    objective = (
        1.0 * metric("spike_day_q50_mae")
        + 0.5 * metric("daily_max_q50_mae")
        + 0.3 * metric("q99_underprediction_mean")
        + coverage_penalty
        + lambda_q50 * normal_q50_regression
        + lambda_pb * normal_pinball_regression
    )
    return {
        "objective": float(objective),
        "coverage_penalty": float(coverage_penalty),
        "normal_q50_regression_penalty": float(lambda_q50 * normal_q50_regression),
        "normal_pinball_regression_penalty": float(lambda_pb * normal_pinball_regression),
        "q99_underprediction_mean": metric("q99_underprediction_mean"),
    }


def candidate_grid(thresholds: dict[str, list[dict[str, float]]]) -> list[CandidateParams]:
    candidates: list[CandidateParams] = []
    for item in thresholds["day"]:
        for k in K_GRID:
            candidates.append(
                CandidateParams(
                    method="hard_switch_daily",
                    gate_type="daily",
                    day_threshold_quantile=item["quantile"],
                    day_threshold_value=item["value"],
                    k=k,
                    q_scale_template="uniform",
                    hard_switch=True,
                )
            )
            candidates.append(
                CandidateParams(
                    method="uniform_morph_daily",
                    gate_type="daily",
                    day_threshold_quantile=item["quantile"],
                    day_threshold_value=item["value"],
                    k=k,
                    q_scale_template="uniform",
                )
            )
            for template in ["mild_tail", "tail", "aggressive_tail"]:
                candidates.append(
                    CandidateParams(
                        method="quantile_tiered_morph_daily",
                        gate_type="daily",
                        day_threshold_quantile=item["quantile"],
                        day_threshold_value=item["value"],
                        k=k,
                        q_scale_template=template,
                    )
                )
    for item in thresholds["hour"]:
        for k in K_GRID:
            candidates.append(
                CandidateParams(
                    method="uniform_morph_hourly",
                    gate_type="hourly",
                    hour_threshold_quantile=item["quantile"],
                    hour_threshold_value=item["value"],
                    k=k,
                    q_scale_template="uniform",
                )
            )
            for template in ["mild_tail", "tail", "aggressive_tail"]:
                candidates.append(
                    CandidateParams(
                        method="quantile_tiered_morph_hourly",
                        gate_type="hourly",
                        hour_threshold_quantile=item["quantile"],
                        hour_threshold_value=item["value"],
                        k=k,
                        q_scale_template=template,
                    )
                )
    for day_item in thresholds["day"]:
        for hour_item in thresholds["hour"]:
            for k in K_GRID:
                candidates.append(
                    CandidateParams(
                        method="uniform_morph_max_daily_hourly",
                        gate_type="max_daily_hourly",
                        day_threshold_quantile=day_item["quantile"],
                        day_threshold_value=day_item["value"],
                        hour_threshold_quantile=hour_item["quantile"],
                        hour_threshold_value=hour_item["value"],
                        k=k,
                        q_scale_template="uniform",
                    )
                )
                for template in ["mild_tail", "tail", "aggressive_tail"]:
                    candidates.append(
                        CandidateParams(
                            method="quantile_tiered_morph_max_daily_hourly",
                            gate_type="max_daily_hourly",
                            day_threshold_quantile=day_item["quantile"],
                            day_threshold_value=day_item["value"],
                            hour_threshold_quantile=hour_item["quantile"],
                            hour_threshold_value=hour_item["value"],
                            k=k,
                            q_scale_template=template,
                        )
                    )
    return candidates


def apply_candidate(winsor: pd.DataFrame, raw: pd.DataFrame, params: CandidateParams, *, split_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if params.method == "winsor_only":
        repaired, stats = repair_monotonic_quantiles(winsor.copy(), method_name="winsor_only", split_name=split_name)
        return repaired, stats
    if params.method == "raw_only":
        repaired, stats = repair_monotonic_quantiles(raw.copy(), method_name="raw_only", split_name=split_name)
        repaired["model"] = "raw_only"
        return repaired, stats
    base_weight = base_weight_for_frame(winsor, params)
    scales = q_scale_values(winsor["quantile"].unique(), params.q_scale_template)
    method_name = params.method
    return morph_predictions(winsor, raw, base_weight=base_weight, q_scale=scales, method_name=method_name, split_name=split_name)


def repair_impact_rows(
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    params: CandidateParams,
    *,
    split_name: str,
) -> list[dict[str, Any]]:
    if params.method in {"winsor_only", "raw_only"}:
        source = winsor if params.method == "winsor_only" else raw.assign(model="raw_only")
        before = source.sort_values(["ds", "quantile"]).reset_index(drop=True).copy()
        clip_stats = {"clip_count": 0, "clip_ratio": 0.0, "max_preclip_weight": 0.0}
    else:
        base_weight = base_weight_for_frame(winsor, params)
        scales = q_scale_values(winsor["quantile"].unique(), params.q_scale_template)
        before, clip_stats = build_morphed_prediction_frame(
            winsor,
            raw,
            base_weight=base_weight,
            q_scale=scales,
            method_name=params.method,
            split_name=split_name,
        )
    after, repair_stats = repair_monotonic_quantiles(before, method_name=params.method, split_name=split_name)
    repair_stats.update(clip_stats)
    before_stats = repair_monotonic_quantiles(before, method_name=params.method, split_name=split_name)[1]
    before_stats.update(clip_stats)
    rows: list[dict[str, Any]] = []
    for stage, frame, stats in [
        ("before_repair", before, before_stats),
        ("after_repair", after, repair_stats),
    ]:
        rows.append(
            {
                "method": params.method,
                "split": split_name,
                "repair_stage": stage,
                **compute_scorecard_metrics(frame),
                **stats,
            }
        )
    return rows


def representative_params(validation_grid: pd.DataFrame, best_params: CandidateParams) -> list[CandidateParams]:
    selected: list[CandidateParams] = [best_params]
    seen = {params_identity(best_params)}
    for method in REPRESENTATIVE_METHODS:
        subset = validation_grid.loc[validation_grid["method"].eq(method)].sort_values(["objective", "method"])
        if subset.empty:
            continue
        params = candidate_params_from_row(subset.iloc[0])
        identity = params_identity(params)
        if identity in seen:
            continue
        selected.append(params)
        seen.add(identity)
    return selected


def params_identity(params: CandidateParams) -> tuple[Any, ...]:
    return (
        params.method,
        params.gate_type,
        params.day_threshold_quantile,
        params.day_threshold_value,
        params.hour_threshold_quantile,
        params.hour_threshold_value,
        params.k,
        params.q_scale_template,
        params.hard_switch,
    )


def candidate_params_from_row(row: pd.Series) -> CandidateParams:
    return CandidateParams(
        method=str(row["method"]),
        gate_type=str(row["gate_type"]),
        day_threshold_quantile=finite_optional_float(row.get("day_threshold_quantile")),
        day_threshold_value=finite_optional_float(row.get("day_threshold_value")),
        hour_threshold_quantile=finite_optional_float(row.get("hour_threshold_quantile")),
        hour_threshold_value=finite_optional_float(row.get("hour_threshold_value")),
        k=float(row["k"]),
        q_scale_template=str(row["q_scale_template"]),
        hard_switch=bool(row["hard_switch"]),
    )


def finite_optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def frame_for_params(
    frames: dict[str, pd.DataFrame],
    repairs: dict[str, dict[str, Any]],
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    params: CandidateParams,
    *,
    split_name: str,
) -> pd.DataFrame:
    if params.method not in frames:
        frame, repair = apply_candidate(winsor, raw, params, split_name=split_name)
        frames[params.method] = frame
        repairs[params.method] = repair
    return frames[params.method]


def oracle_candidate() -> CandidateParams:
    return CandidateParams(method="oracle_morph_upper_bound", gate_type="oracle_spike_day", q_scale_template="uniform")


def select_best_candidate(
    winsor_select: pd.DataFrame,
    raw_select: pd.DataFrame,
    thresholds: dict[str, list[dict[str, float]]],
) -> tuple[CandidateParams, pd.DataFrame, list[dict[str, Any]]]:
    context = wide_selection_context(winsor_select, raw_select)
    winsor_params = CandidateParams(method="winsor_only", gate_type="daily", q_scale_template="uniform")
    winsor_metrics, _ = evaluate_winsor_wide(context, winsor_params)
    rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    best_params: CandidateParams | None = None
    best_objective = float("inf")
    for params in candidate_grid(thresholds):
        metrics, repair_stats = evaluate_candidate_wide(context, params)
        objective = compute_selection_objective(metrics, winsor_metrics)
        row = {**asdict(params), **metrics, **objective, **repair_stats}
        rows.append(row)
        repair_rows.append(repair_stats)
        if objective["objective"] < best_objective:
            best_objective = objective["objective"]
            best_params = params
    if best_params is None:
        raise RuntimeError("Failed to select score-gated morphing parameters.")
    return best_params, pd.DataFrame(rows).sort_values(["objective", "method"]).reset_index(drop=True), repair_rows


def evaluate_winsor_wide(context: WideSelectionContext, params: CandidateParams) -> tuple[dict[str, float], dict[str, Any]]:
    repaired, repair_stats = repair_prediction_matrix(context.winsor_pred, method_name=params.method, split_name="validation_select")
    repair_stats.update({"clip_count": 0, "clip_ratio": 0.0, "max_preclip_weight": 0.0})
    return selection_metrics_from_matrix(context, repaired), repair_stats


def baseline_rows(frames: dict[str, pd.DataFrame], *, split_name: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    for name, frame in frames.items():
        _, repair = repair_monotonic_quantiles(frame.copy(), method_name=name, split_name=split_name)
        metrics = compute_scorecard_metrics(frame)
        rows.append({"method": name, "split": split_name, "deployable": True, **metrics})
        repair_rows.append(repair)
    return pd.DataFrame(rows), repair_rows


def scorecard_rows(frames: dict[str, pd.DataFrame], *, split_name: str, selected_method: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method in ordered_method_names(frames.keys()):
        row = {
            "method": method,
            "split": split_name,
            "deployable": method != "oracle_morph_upper_bound",
            "selected": method == selected_method,
            **compute_scorecard_metrics(frames[method]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def ordered_method_names(methods: Iterable[str]) -> list[str]:
    present = list(dict.fromkeys(methods))
    order = [method for method in HEADLINE_METHODS if method in present]
    order.extend(method for method in present if method not in order)
    return order


def write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = strict_json_value(payload)
    text = json.dumps(cleaned, indent=2, allow_nan=False, sort_keys=True)
    path.write_text(text, encoding="utf-8")
    with path.open("r", encoding="utf-8") as handle:
        json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def strict_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return strict_json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return str(value)
    return value


def format_metric(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}f}"


def format_split_line(summary: dict[str, Any]) -> str:
    return (
        f"- `{summary['label']}`: {summary['date_min']} to {summary['date_max']}, "
        f"{summary['day_count']} days, {summary['row_count']} rows."
    )


def markdown_metrics_table(scorecard: pd.DataFrame, methods: Iterable[str]) -> str:
    columns = [
        "method",
        "q50_mae",
        "normal_day_q50_mae",
        "spike_day_q50_mae",
        "pinball",
        "q99_underprediction_mean",
        "coverage_80",
        "coverage_90",
        "coverage_98",
    ]
    lines = [
        "| method | q50_mae | normal_day_q50_mae | spike_day_q50_mae | pinball | q99_underprediction_mean | coverage_80 | coverage_90 | coverage_98 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        subset = scorecard.loc[scorecard["method"].eq(method)]
        if subset.empty:
            continue
        row = subset.iloc[0]
        values = [str(row["method"])] + [format_metric(row.get(column)) for column in columns[1:]]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def metric_lookup(scorecard: pd.DataFrame, method: str, column: str) -> float | None:
    subset = scorecard.loc[scorecard["method"].eq(method)]
    if subset.empty or column not in subset.columns:
        return None
    value = subset.iloc[0][column]
    if pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def metric_delta(scorecard: pd.DataFrame, left: str, right: str, column: str) -> str:
    left_value = metric_lookup(scorecard, left, column)
    right_value = metric_lookup(scorecard, right, column)
    if left_value is None or right_value is None:
        return "n/a"
    return format_metric(left_value - right_value)


def repair_stage_delta(impact: pd.DataFrame, split_name: str, column: str) -> str:
    subset = impact.loc[impact["split"].eq(split_name)]
    before = subset.loc[subset["repair_stage"].eq("before_repair"), column]
    after = subset.loc[subset["repair_stage"].eq("after_repair"), column]
    if before.empty or after.empty:
        return "n/a"
    return format_metric(float(after.iloc[0]) - float(before.iloc[0]))


def repair_impact_table(impact: pd.DataFrame) -> str:
    columns = [
        "split",
        "repair_stage",
        "q50_mae",
        "pinball",
        "coverage_80",
        "coverage_90",
        "coverage_98",
        "q99_underprediction_mean",
        "crossing_before_count",
        "repair_count",
        "mean_repair_size",
        "p95_repair_size",
        "max_repair_size",
    ]
    lines = [
        "| split | stage | q50_mae | pinball | cov80 | cov90 | cov98 | q99_under_mean | crossing_before | repair_count | mean_repair | p95_repair | max_repair |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in impact.loc[:, columns].iterrows():
        values = [
            str(row["split"]),
            str(row["repair_stage"]),
            format_metric(row["q50_mae"]),
            format_metric(row["pinball"]),
            format_metric(row["coverage_80"]),
            format_metric(row["coverage_90"]),
            format_metric(row["coverage_98"]),
            format_metric(row["q99_underprediction_mean"]),
            str(int(row["crossing_before_count"])),
            str(int(row["repair_count"])),
            format_metric(row["mean_repair_size"]),
            format_metric(row["p95_repair_size"]),
            format_metric(row["max_repair_size"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    *,
    best_params: CandidateParams,
    discovery: dict[str, Any],
    validation_scorecard: pd.DataFrame,
    test_scorecard: pd.DataFrame,
    repair_stats: pd.DataFrame,
    repair_impact: pd.DataFrame,
    validation_grid: pd.DataFrame,
) -> None:
    best_test = test_scorecard.loc[test_scorecard["method"].eq(best_params.method)]
    best_line = ""
    if not best_test.empty:
        row = best_test.iloc[0]
        best_line = (
            f"- Best deployable method on test: `{best_params.method}` with "
            f"q50_mae={row.get('q50_mae', float('nan')):.4f}, "
            f"spike_day_q50_mae={row.get('spike_day_q50_mae', float('nan')):.4f}, "
            f"pinball={row.get('pinball', float('nan')):.4f}."
        )
    max_repair = float(repair_stats["max_repair_size"].max()) if not repair_stats.empty else 0.0
    splits = {item["label"]: item for item in discovery["splits"]}
    inputs = {item["label"]: item["path"] for item in discovery["inputs"]}
    headline_methods = ordered_method_names(test_scorecard["method"].tolist())
    headline_table = markdown_metrics_table(test_scorecard, headline_methods)
    validation_table = markdown_metrics_table(validation_scorecard, headline_methods)
    repair_table = repair_impact_table(repair_impact)
    selected_changed = best_params.method != PHASE1_REFERENCE_SELECTED_METHOD
    raw_normal_delta = metric_delta(test_scorecard, best_params.method, "raw_only", "normal_day_q50_mae")
    raw_spike_delta = metric_delta(test_scorecard, best_params.method, "raw_only", "spike_day_q50_mae")
    winsor_spike_delta = metric_delta(test_scorecard, best_params.method, "winsor_only", "spike_day_q50_mae")
    q99_vs_winsor = metric_delta(test_scorecard, best_params.method, "winsor_only", "q99_underprediction_mean")
    q99_vs_raw = metric_delta(test_scorecard, best_params.method, "raw_only", "q99_underprediction_mean")
    hourly_rank = validation_grid.loc[validation_grid["method"].eq("uniform_morph_hourly"), "objective"].min()
    max_rank = validation_grid.loc[validation_grid["method"].eq("uniform_morph_max_daily_hourly"), "objective"].min()
    report = f"""# Score-Gated Quantile Morphing Report

## Goal

Evaluate whether score-gated morphing between winsor and raw NHITS quantile surfaces creates a useful normal/spike Pareto tradeoff.

## Protocol

- Validation is split by day into calibration and selection segments.
- Threshold values are computed from validation calibration only.
- Test is apply-only with frozen selected params.
- Raw truth `y` replaces all prediction-frame targets before metrics.
- Joins are strict on `ds + quantile`; no silent inner joins are allowed.
- Quantile monotonic repair is applied and audited.
- Tail lift, CQR, retrieval, and weight extrapolation are not used in this phase.

## Input And Split Summary

- winsor validation: `{inputs.get('winsor_validation')}`
- winsor test: `{inputs.get('winsor_test')}`
- raw validation: `{inputs.get('raw_validation')}`
- raw test: `{inputs.get('raw_test')}`
- raw feature store / truth source: `{inputs.get('raw_feature_store')}`
{format_split_line(splits['validation_calib'])}
{format_split_line(splits['validation_select'])}
{format_split_line(splits['test'])}
- `threshold_source`: validation_calib only.
- `test`: apply-only with frozen selected params.

## Selected Params

```json
{json.dumps(strict_json_value(asdict(best_params)), indent=2, allow_nan=False)}
```

## Headline

{best_line}

Selected method changed in Phase1.1: `{selected_changed}`. Phase1 reference selected method was `{PHASE1_REFERENCE_SELECTED_METHOD}`.

### Test Scorecard

{headline_table}

### Validation Select Scorecard

{validation_table}

## Pareto Interpretation

- `{best_params.method}` is selected by the validation-select objective, not by test.
- Against `raw_only` on test, selected normal-day q50 MAE delta is {raw_normal_delta}; spike-day q50 MAE delta is {raw_spike_delta}. Negative is better for the selected method.
- Against `winsor_only` on test, selected spike-day q50 MAE delta is {winsor_spike_delta}. This is the main reason winsor-only is not enough for spike amplitude.
- The current conclusion is a Pareto tradeoff, not proof that morphing is a global winner over `raw_only`.

## Hourly/Max Attribution

- Phase1.1 adds deployable `uniform_morph_hourly` and `uniform_morph_max_daily_hourly` ablations so gate type is no longer confounded with tiered q-scale.
- Best validation objective among `uniform_morph_hourly`: {format_metric(hourly_rank)}.
- Best validation objective among `uniform_morph_max_daily_hourly`: {format_metric(max_rank)}.
- If hourly/max remain worse here, the evidence is about gate type under the same uniform q-scale constraint, not about tail-tiering alone.

## Oracle Definition

- `oracle_morph_upper_bound` is a day-level actual-spike diagnostic: it uses the validation/test frame's realized daily-max q95 spike-day label, sets whole-day weight to raw on those spike days, and otherwise stays with winsor.
- It is not a full theoretical upper bound, not an hour-level oracle, and not an unconstrained per-timestamp best-expert switch.
- It still uses morphing, clipping, and monotonic repair, so interpret it as a current-oracle diagnostic variant.

## Repair Audit

- Max repair size: {max_repair:.6f}
- Repair rows are in `repair_stats.csv`.

### Selected Repair Impact

{repair_table}

- Test repair delta q50_mae: {repair_stage_delta(repair_impact, 'test', 'q50_mae')}.
- Test repair delta pinball: {repair_stage_delta(repair_impact, 'test', 'pinball')}.
- Test repair delta coverage_80: {repair_stage_delta(repair_impact, 'test', 'coverage_80')}.
- Large repair counts mean part of the final quantile-surface behavior may come from cumulative-max consistency repair, not only from the gate.

## Q99 And Coverage

- `q99_underprediction_mean` only measures positive underprediction gaps in daily q99 maxima; it does not penalize overprediction directly.
- Selected vs winsor q99 underprediction mean delta on test: {q99_vs_winsor}.
- Selected vs raw q99 underprediction mean delta on test: {q99_vs_raw}.
- Coverage is interpreted against targets 80/90/98; higher is not automatically better because over-wide intervals can look well-covered while degrading pinball.

## Decision Rule

Current Phase1.1 classification: `Morphing has Pareto value but is not a global winner over raw_only.`

Do not enter tail_lift or CQR until the uniform hourly/max ablation, oracle definition caveat, and repair impact diagnostic have been reviewed.

## Outputs

- `best_params.json`
- `validation_select_metrics.csv`
- `test_metrics.csv`
- `scorecard.csv`
- `repair_stats.csv`
- `repair_impact_metrics.csv`
- `weight_diagnostics.csv`
- `score_gated_morph_validation_select.parquet`
- `score_gated_morph_test.parquet`
- `oracle_morph_upper_bound_validation_select.parquet`
- `oracle_morph_upper_bound_test.parquet`
"""
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    winsor_val_path = Path(args.winsor_validation)
    winsor_test_path = Path(args.winsor_test)
    raw_val_path = Path(args.raw_validation)
    raw_test_path = Path(args.raw_test)
    feature_store_path = Path(args.feature_store)

    winsor_val = read_prediction(winsor_val_path, "winsor validation prediction")
    winsor_test = read_prediction(winsor_test_path, "winsor test prediction")
    raw_val = read_prediction(raw_val_path, "raw validation prediction")
    raw_test = read_prediction(raw_test_path, "raw test prediction")
    feature_store = read_feature_store(feature_store_path)

    discovery = {
        "inputs": [
            discovery_summary(winsor_val_path, "winsor_validation", winsor_val),
            discovery_summary(winsor_test_path, "winsor_test", winsor_test),
            discovery_summary(raw_val_path, "raw_validation", raw_val),
            discovery_summary(raw_test_path, "raw_test", raw_test),
            discovery_summary(feature_store_path, "raw_feature_store", feature_store),
        ],
        "target_replacement": [
            summarize_target_replacement(winsor_val, feature_store, label="winsor_validation"),
            summarize_target_replacement(winsor_test, feature_store, label="winsor_test"),
            summarize_target_replacement(raw_val, feature_store, label="raw_validation"),
            summarize_target_replacement(raw_test, feature_store, label="raw_test"),
        ],
    }

    validate_aligned_predictions(winsor_val, raw_val, label="validation")
    validate_aligned_predictions(winsor_test, raw_test, label="test")

    winsor_val = replace_with_raw_context(winsor_val, feature_store, label="winsor validation")
    winsor_test = replace_with_raw_context(winsor_test, feature_store, label="winsor test")
    raw_val = replace_with_raw_context(raw_val, feature_store, label="raw validation")
    raw_test = replace_with_raw_context(raw_test, feature_store, label="raw test")

    winsor_calib, winsor_select = split_validation_calib_select(winsor_val)
    raw_calib, raw_select = split_validation_calib_select(raw_val)
    validate_aligned_predictions(winsor_calib, raw_calib, label="validation_calib")
    validate_aligned_predictions(winsor_select, raw_select, label="validation_select")

    thresholds = threshold_grid_from_calib(winsor_calib)
    discovery["splits"] = [
        split_summary(winsor_calib, "validation_calib"),
        split_summary(winsor_select, "validation_select"),
        split_summary(winsor_test, "test"),
    ]
    discovery["thresholds"] = thresholds
    write_strict_json(output_dir / "discovery_summary.json", discovery)

    best_params, validation_grid, validation_repair_rows = select_best_candidate(winsor_select, raw_select, thresholds)
    validation_grid.to_csv(output_dir / "validation_select_metrics.csv", index=False)

    validation_frames: dict[str, pd.DataFrame] = {
        "winsor_only": winsor_select,
        "raw_only": raw_select.assign(model="raw_only"),
    }
    test_frames: dict[str, pd.DataFrame] = {
        "winsor_only": winsor_test,
        "raw_only": raw_test.assign(model="raw_only"),
    }
    validation_repairs: dict[str, dict[str, Any]] = {}
    test_repairs: dict[str, dict[str, Any]] = {}
    representatives = representative_params(validation_grid, best_params)
    for params in representatives:
        frame_for_params(
            validation_frames,
            validation_repairs,
            winsor_select,
            raw_select,
            params,
            split_name="validation_select",
        )
        frame_for_params(test_frames, test_repairs, winsor_test, raw_test, params, split_name="test")

    selected_val = validation_frames[best_params.method]
    selected_test = test_frames[best_params.method]
    selected_val.to_parquet(output_dir / "score_gated_morph_validation_select.parquet", index=False)
    selected_test.to_parquet(output_dir / "score_gated_morph_test.parquet", index=False)

    oracle = oracle_candidate()
    oracle_val, oracle_val_repair = apply_candidate(winsor_select, raw_select, oracle, split_name="validation_select")
    oracle_test, oracle_test_repair = apply_candidate(winsor_test, raw_test, oracle, split_name="test")
    validation_frames[oracle.method] = oracle_val
    test_frames[oracle.method] = oracle_test
    validation_repairs[oracle.method] = oracle_val_repair
    test_repairs[oracle.method] = oracle_test_repair
    oracle_val.to_parquet(output_dir / "oracle_morph_upper_bound_validation_select.parquet", index=False)
    oracle_test.to_parquet(output_dir / "oracle_morph_upper_bound_test.parquet", index=False)

    test_scorecard = scorecard_rows(test_frames, split_name="test", selected_method=best_params.method)
    test_scorecard.to_csv(output_dir / "test_metrics.csv", index=False)
    validation_scorecard = scorecard_rows(
        validation_frames,
        split_name="validation_select",
        selected_method=best_params.method,
    )
    scorecard = pd.concat([validation_scorecard, test_scorecard], axis=0, ignore_index=True)
    scorecard.to_csv(output_dir / "scorecard.csv", index=False)

    baseline_repair = []
    for split_name, frames in [("validation_select", validation_frames), ("test", test_frames)]:
        for name in ["winsor_only", "raw_only"]:
            _, repair = repair_monotonic_quantiles(frames[name].copy(), method_name=name, split_name=split_name)
            baseline_repair.append(repair)

    repair_stats = pd.DataFrame(
        [
            *validation_repair_rows,
            *validation_repairs.values(),
            *test_repairs.values(),
            *baseline_repair,
        ]
    )
    repair_stats.to_csv(output_dir / "repair_stats.csv", index=False)

    repair_impact = pd.DataFrame(
        [
            *repair_impact_rows(winsor_select, raw_select, best_params, split_name="validation_select"),
            *repair_impact_rows(winsor_test, raw_test, best_params, split_name="test"),
        ]
    )
    repair_impact.to_csv(output_dir / "repair_impact_metrics.csv", index=False)

    weight_diag = validation_grid.loc[
        :,
        [
            "method",
            "gate_type",
            "day_threshold_quantile",
            "day_threshold_value",
            "hour_threshold_quantile",
            "hour_threshold_value",
            "k",
            "q_scale_template",
            "objective",
            "clip_count",
            "clip_ratio",
            "max_preclip_weight",
        ],
    ].copy()
    weight_diag.to_csv(output_dir / "weight_diagnostics.csv", index=False)

    best_row = validation_grid.iloc[0].to_dict()
    params_payload = {
        "selected_method": best_params.method,
        "selected_params": asdict(best_params),
        "threshold_source": "validation_calib",
        "objective_components": best_row,
        "validation_calib_date_range": discovery["splits"][0],
        "validation_select_date_range": discovery["splits"][1],
        "test_date_range": discovery["splits"][2],
        "input_files": {
            "winsor_validation": str(winsor_val_path),
            "winsor_test": str(winsor_test_path),
            "raw_validation": str(raw_val_path),
            "raw_test": str(raw_test_path),
            "feature_store": str(feature_store_path),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": "First-stage offline morphing only: no tail_lift, no CQR, no retrieval.",
    }
    write_strict_json(output_dir / "best_params.json", params_payload)
    write_report(
        output_dir,
        best_params=best_params,
        discovery=discovery,
        validation_scorecard=validation_scorecard,
        test_scorecard=test_scorecard,
        repair_stats=repair_stats,
        repair_impact=repair_impact,
        validation_grid=validation_grid,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run first-stage score-gated quantile morphing experiment.")
    parser.add_argument("--winsor-validation", required=True)
    parser.add_argument("--winsor-test", required=True)
    parser.add_argument("--raw-validation", required=True)
    parser.add_argument("--raw-test", required=True)
    parser.add_argument("--feature-store", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"score_gated_quantile_morphing failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
