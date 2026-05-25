import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (SCRIPT_DIR, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_score_gated_quantile_morphing as morph


DEFAULT_PHASE1_DIR = Path("/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513")
DEFAULT_OUTPUT_DIR = DEFAULT_PHASE1_DIR / "focused_triage"
DEFAULT_CONFIG_PATH = Path("configs/experiments/pjm_current_full_nhits_spike_score_v2_retrieval.yaml")
RISK_COLUMNS = ("spike_occurrence_score", "spike_magnitude_score")
TAIL_QUANTILES = (0.90, 0.95, 0.99)
METHOD_ORDER = ("winsor_only", "raw_only", "selected_morph", "hard_switch_daily", "uniform_morph_daily", "uniform_morph_hourly")


@dataclass(frozen=True)
class FrozenThresholds:
    daily_spike_thresholds: dict[str, float]
    hourly_spike_thresholds: dict[str, float]
    score_thresholds: dict[str, float]
    selected_params: dict[str, Any]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return max(0.0, center - half), min(1.0, center + half)


def sigmoid(values: pd.Series | np.ndarray, *, threshold: float, k: float) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    z = np.clip(float(k) * (array - float(threshold)), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def normalize_context(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"ds", "y", *RISK_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Context frame missing required columns: {missing}")
    context = frame.loc[:, ["ds", "y", *RISK_COLUMNS]].copy()
    context["ds"] = pd.to_datetime(context["ds"])
    if context["ds"].duplicated().any():
        inconsistent_columns = []
        grouped = context.groupby("ds", sort=True, dropna=False)
        for column in ["y", *RISK_COLUMNS]:
            if (grouped[column].nunique(dropna=False) > 1).any():
                inconsistent_columns.append(column)
        if inconsistent_columns:
            raise ValueError(f"Context frame has inconsistent ds context columns: {inconsistent_columns}")
        context = context.drop_duplicates("ds", keep="first")
    return context.sort_values("ds").reset_index(drop=True)


def add_risk_columns(context: pd.DataFrame, selected_params: dict[str, Any] | None = None) -> pd.DataFrame:
    output = normalize_context(context)
    output["day"] = output["ds"].dt.floor("D")
    output["hourly_risk"] = output["spike_occurrence_score"].astype(float) + output["spike_magnitude_score"].astype(float)
    daily = daily_context(output)
    output = output.merge(daily.loc[:, ["day", "daily_risk"]], on="day", how="left", validate="many_to_one")
    params = selected_params or {}
    k = float(params.get("k", 2.0))
    day_threshold = params.get("day_threshold_value")
    hour_threshold = params.get("hour_threshold_value")
    if day_threshold is not None:
        output["selected_daily_gate"] = sigmoid(output["daily_risk"], threshold=float(day_threshold), k=k)
    else:
        output["selected_daily_gate"] = np.nan
    if hour_threshold is not None:
        output["selected_hourly_gate"] = sigmoid(output["hourly_risk"], threshold=float(hour_threshold), k=k)
    else:
        output["selected_hourly_gate"] = np.nan
    if day_threshold is None and hour_threshold is None:
        output["selected_weight"] = np.nan
    else:
        output["selected_weight"] = np.nanmax(
            np.vstack(
                [
                    output["selected_daily_gate"].to_numpy(dtype=float),
                    output["selected_hourly_gate"].to_numpy(dtype=float),
                ]
            ),
            axis=0,
        )
    return output


def daily_context(context: pd.DataFrame) -> pd.DataFrame:
    enriched = context.copy()
    if "day" not in enriched.columns:
        enriched["day"] = pd.to_datetime(enriched["ds"]).dt.floor("D")
    daily = enriched.groupby("day", sort=True).agg(
        daily_max=("y", "max"),
        occurrence_mean=("spike_occurrence_score", "mean"),
        magnitude_max=("spike_magnitude_score", "max"),
    )
    daily["daily_risk"] = daily["occurrence_mean"].astype(float) + daily["magnitude_max"].astype(float)
    return daily.reset_index()


def build_frozen_thresholds(calib_context: pd.DataFrame, selected_params: dict[str, Any] | None = None) -> FrozenThresholds:
    context = add_risk_columns(calib_context, selected_params)
    daily = daily_context(context)
    daily_spikes = {
        "daily_max_q95": float(daily["daily_max"].quantile(0.95)),
        "daily_max_q99": float(daily["daily_max"].quantile(0.99)),
        "abs_daily_max_gt_100": 100.0,
        "abs_daily_max_gt_150": 150.0,
        "abs_daily_max_gt_200": 200.0,
    }
    hourly_spikes = {
        "hourly_y_q95": float(context["y"].quantile(0.95)),
        "hourly_y_q99": float(context["y"].quantile(0.99)),
        "abs_hourly_y_gt_100": 100.0,
        "abs_hourly_y_gt_150": 150.0,
        "abs_hourly_y_gt_200": 200.0,
    }
    score_thresholds = {
        "daily_q50": float(daily["daily_risk"].quantile(0.50)),
        "daily_q70": float(daily["daily_risk"].quantile(0.70)),
        "daily_q90": float(daily["daily_risk"].quantile(0.90)),
        "hourly_q50": float(context["hourly_risk"].quantile(0.50)),
        "hourly_q70": float(context["hourly_risk"].quantile(0.70)),
        "hourly_q90": float(context["hourly_risk"].quantile(0.90)),
    }
    return FrozenThresholds(
        daily_spike_thresholds=daily_spikes,
        hourly_spike_thresholds=hourly_spikes,
        score_thresholds=score_thresholds,
        selected_params=dict(selected_params or {}),
    )


def daily_bucket_masks(daily: pd.DataFrame, thresholds: FrozenThresholds) -> list[tuple[str, str, pd.Series]]:
    t = thresholds.score_thresholds
    masks = [
        ("all", "all days", pd.Series(True, index=daily.index)),
        ("score_q0_q50", f"daily_risk <= {t['daily_q50']:.6f}", daily["daily_risk"] <= t["daily_q50"]),
        ("score_q50_q70", f"{t['daily_q50']:.6f} < daily_risk <= {t['daily_q70']:.6f}", (daily["daily_risk"] > t["daily_q50"]) & (daily["daily_risk"] <= t["daily_q70"])),
        ("score_q70_q90", f"{t['daily_q70']:.6f} < daily_risk <= {t['daily_q90']:.6f}", (daily["daily_risk"] > t["daily_q70"]) & (daily["daily_risk"] <= t["daily_q90"])),
        ("score_q90_q100", f"daily_risk > {t['daily_q90']:.6f}", daily["daily_risk"] > t["daily_q90"]),
    ]
    if "selected_daily_gate" in daily.columns:
        for cutoff in (0.5, 0.8, 0.95):
            masks.append((f"selected_daily_gate_ge_{cutoff}", f"selected_daily_gate >= {cutoff}", daily["selected_daily_gate"] >= cutoff))
    return masks


def hourly_bucket_masks(context: pd.DataFrame, thresholds: FrozenThresholds) -> list[tuple[str, str, pd.Series]]:
    t = thresholds.score_thresholds
    masks = [
        ("all", "all hours", pd.Series(True, index=context.index)),
        ("score_q0_q50", f"hourly_risk <= {t['hourly_q50']:.6f}", context["hourly_risk"] <= t["hourly_q50"]),
        ("score_q50_q70", f"{t['hourly_q50']:.6f} < hourly_risk <= {t['hourly_q70']:.6f}", (context["hourly_risk"] > t["hourly_q50"]) & (context["hourly_risk"] <= t["hourly_q70"])),
        ("score_q70_q90", f"{t['hourly_q70']:.6f} < hourly_risk <= {t['hourly_q90']:.6f}", (context["hourly_risk"] > t["hourly_q70"]) & (context["hourly_risk"] <= t["hourly_q90"])),
        ("score_q90_q100", f"hourly_risk > {t['hourly_q90']:.6f}", context["hourly_risk"] > t["hourly_q90"]),
    ]
    if "selected_hourly_gate" in context.columns:
        for cutoff in (0.5, 0.8, 0.95):
            masks.append((f"selected_hourly_gate_ge_{cutoff}", f"selected_hourly_gate >= {cutoff}", context["selected_hourly_gate"] >= cutoff))
    return masks


def spike_interpretation(rate: float, low: float, high: float, count: int) -> str:
    if count < 5:
        return "too_sparse"
    if high < 0.5:
        return "tail_risk_or_sparse_not_median_shift"
    if low > 0.5:
        return "median_shift_supported"
    return "ambiguous"


def daily_risk_bucket_rows(context: pd.DataFrame, thresholds: FrozenThresholds, *, split_name: str) -> list[dict[str, Any]]:
    enriched = add_risk_columns(context, thresholds.selected_params)
    daily = daily_context(enriched)
    daily_gate = enriched.groupby("day", sort=True)["selected_daily_gate"].first().reset_index()
    daily = daily.merge(daily_gate, on="day", how="left", validate="one_to_one")
    rows: list[dict[str, Any]] = []
    for definition, threshold in thresholds.daily_spike_thresholds.items():
        spike = daily["daily_max"].astype(float) > float(threshold)
        for bucket, rule, mask in daily_bucket_masks(daily, thresholds):
            sub = daily.loc[mask].copy()
            sub_spike = spike.loc[mask]
            count = int(len(sub))
            spike_count = int(sub_spike.sum())
            rate = float(spike_count / count) if count else 0.0
            low, high = wilson_interval(spike_count, count)
            rows.append(
                {
                    "split": split_name,
                    "spike_definition": definition,
                    "bucket": bucket,
                    "bucket_rule": rule,
                    "day_count": count,
                    "spike_day_count": spike_count,
                    "spike_rate": rate,
                    "wilson_low": low,
                    "wilson_high": high,
                    "mean_daily_max": finite_mean(sub["daily_max"]),
                    "p50_daily_max": finite_quantile(sub["daily_max"], 0.50),
                    "p90_daily_max": finite_quantile(sub["daily_max"], 0.90),
                    "p99_daily_max": finite_quantile(sub["daily_max"], 0.99),
                    "mean_day_score": finite_mean(sub["daily_risk"]),
                    "p50_day_score": finite_quantile(sub["daily_risk"], 0.50),
                    "p90_day_score": finite_quantile(sub["daily_risk"], 0.90),
                    "interpretation": spike_interpretation(rate, low, high, count),
                }
            )
    return rows


def hourly_risk_bucket_rows(context: pd.DataFrame, thresholds: FrozenThresholds, *, split_name: str) -> list[dict[str, Any]]:
    enriched = add_risk_columns(context, thresholds.selected_params)
    rows: list[dict[str, Any]] = []
    for definition, threshold in thresholds.hourly_spike_thresholds.items():
        spike = enriched["y"].astype(float) > float(threshold)
        for bucket, rule, mask in hourly_bucket_masks(enriched, thresholds):
            sub = enriched.loc[mask].copy()
            sub_spike = spike.loc[mask]
            count = int(len(sub))
            spike_count = int(sub_spike.sum())
            rate = float(spike_count / count) if count else 0.0
            low, high = wilson_interval(spike_count, count)
            rows.append(
                {
                    "split": split_name,
                    "spike_definition": definition,
                    "bucket": bucket,
                    "bucket_rule": rule,
                    "hour_count": count,
                    "spike_hour_count": spike_count,
                    "spike_rate": rate,
                    "wilson_low": low,
                    "wilson_high": high,
                    "mean_y": finite_mean(sub["y"]),
                    "p50_y": finite_quantile(sub["y"], 0.50),
                    "p90_y": finite_quantile(sub["y"], 0.90),
                    "p99_y": finite_quantile(sub["y"], 0.99),
                    "mean_hour_score": finite_mean(sub["hourly_risk"]),
                    "p50_hour_score": finite_quantile(sub["hourly_risk"], 0.50),
                    "p90_hour_score": finite_quantile(sub["hourly_risk"], 0.90),
                    "interpretation": spike_interpretation(rate, low, high, count),
                }
            )
    return rows


def finite_mean(values: pd.Series) -> float:
    if values.empty:
        return float("nan")
    return float(values.astype(float).mean())


def finite_quantile(values: pd.Series, q: float) -> float:
    if values.empty:
        return float("nan")
    return float(values.astype(float).quantile(float(q)))


def prediction_grid(frame: pd.DataFrame) -> pd.DataFrame:
    grid = frame.pivot(index="ds", columns="quantile", values="y_pred").sort_index(axis=1)
    grid.index = pd.to_datetime(grid.index)
    return grid


def quantile_column(grid: pd.DataFrame, target: float) -> float:
    for column in grid.columns:
        if np.isclose(float(column), float(target)):
            return float(column)
    raise ValueError(f"Missing required quantile {target}")


def pinball_loss(y: pd.Series, pred: pd.Series, quantile: float) -> float:
    errors = y.astype(float) - pred.astype(float)
    q = float(quantile)
    return float(np.maximum(q * errors, (q - 1.0) * errors).mean())


def pinball_quantiles(frame: pd.DataFrame, quantiles: Iterable[float]) -> float:
    grid = prediction_grid(frame)
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    losses = []
    for q in quantiles:
        col = quantile_column(grid, q)
        losses.append(pinball_loss(y, grid[col], q))
    return float(np.mean(losses)) if losses else float("nan")


def coverage(frame: pd.DataFrame, lower: float, upper: float) -> float:
    grid = prediction_grid(frame)
    lower_col = quantile_column(grid, lower)
    upper_col = quantile_column(grid, upper)
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    return float(((y >= grid[lower_col].astype(float)) & (y <= grid[upper_col].astype(float))).mean())


def interval_width(frame: pd.DataFrame, lower: float, upper: float) -> float:
    grid = prediction_grid(frame)
    lower_col = quantile_column(grid, lower)
    upper_col = quantile_column(grid, upper)
    return float((grid[upper_col].astype(float) - grid[lower_col].astype(float)).mean())


def q50_mae(frame: pd.DataFrame) -> float:
    grid = prediction_grid(frame)
    q50 = quantile_column(grid, 0.50)
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    return float((y - grid[q50].astype(float)).abs().mean())


def q99_underprediction(frame: pd.DataFrame) -> pd.Series:
    grid = prediction_grid(frame)
    q99 = quantile_column(grid, 0.99)
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    daily = pd.DataFrame({"y": y, "q99": grid[q99].astype(float)})
    daily["day"] = pd.DatetimeIndex(daily.index).floor("D")
    maxima = daily.groupby("day", sort=True)[["y", "q99"]].max()
    return (maxima["y"] - maxima["q99"]).clip(lower=0.0)


def subset_frame_by_days(frame: pd.DataFrame, days: set[pd.Timestamp]) -> pd.DataFrame:
    day = pd.to_datetime(frame["ds"]).dt.floor("D")
    return frame.loc[day.isin(days)].copy()


def subset_frame_by_hours(frame: pd.DataFrame, hours: set[pd.Timestamp]) -> pd.DataFrame:
    ds = pd.to_datetime(frame["ds"])
    return frame.loc[ds.isin(hours)].copy()


def split_days_by_threshold(context: pd.DataFrame, thresholds: FrozenThresholds, definition: str) -> tuple[set[pd.Timestamp], set[pd.Timestamp]]:
    enriched = add_risk_columns(context, thresholds.selected_params)
    daily = daily_context(enriched)
    threshold = thresholds.daily_spike_thresholds.get(definition, thresholds.daily_spike_thresholds["daily_max_q95"])
    spike_days = set(daily.loc[daily["daily_max"].astype(float) > float(threshold), "day"])
    normal_days = set(daily.loc[daily["daily_max"].astype(float) <= float(threshold), "day"])
    return normal_days, spike_days


def metric_row(frame: pd.DataFrame, context: pd.DataFrame, thresholds: FrozenThresholds, spike_definition: str) -> dict[str, float]:
    normal_days, spike_days = split_days_by_threshold(context, thresholds, spike_definition)
    normal_frame = subset_frame_by_days(frame, normal_days)
    spike_frame = subset_frame_by_days(frame, spike_days)
    under = q99_underprediction(frame)
    return {
        "q50_mae": q50_mae(frame),
        "pinball_all": float(morph.compute_metrics(frame).get("pinball", float("nan"))),
        "pinball_q90_q95_q99": pinball_quantiles(frame, TAIL_QUANTILES),
        "q99_underprediction_mean": float(under.mean()) if len(under) else float("nan"),
        "q99_underprediction_p90": float(under.quantile(0.90)) if len(under) else float("nan"),
        "q99_underprediction_max": float(under.max()) if len(under) else float("nan"),
        "coverage_80": coverage(frame, 0.10, 0.90),
        "coverage_90": coverage(frame, 0.05, 0.95),
        "coverage_98": coverage(frame, 0.01, 0.99),
        "interval_width_80_mean": interval_width(frame, 0.10, 0.90),
        "interval_width_90_mean": interval_width(frame, 0.05, 0.95),
        "interval_width_98_mean": interval_width(frame, 0.01, 0.99),
        "normal_day_width_98_mean": interval_width(normal_frame, 0.01, 0.99) if not normal_frame.empty else float("nan"),
        "normal_day_pinball": float(morph.compute_metrics(normal_frame).get("pinball", float("nan"))) if not normal_frame.empty else float("nan"),
        "spike_day_pinball": float(morph.compute_metrics(spike_frame).get("pinball", float("nan"))) if not spike_frame.empty else float("nan"),
        "normal_day_q50_mae": q50_mae(normal_frame) if not normal_frame.empty else float("nan"),
        "spike_day_q50_mae": q50_mae(spike_frame) if not spike_frame.empty else float("nan"),
    }


def daily_regime_day_sets(context: pd.DataFrame, thresholds: FrozenThresholds) -> list[tuple[str, str, set[pd.Timestamp], int]]:
    enriched = add_risk_columns(context, thresholds.selected_params)
    daily = daily_context(enriched)
    daily_gate = enriched.groupby("day", sort=True)["selected_daily_gate"].first().reset_index()
    daily = daily.merge(daily_gate, on="day", how="left", validate="one_to_one")
    regimes = []
    for bucket, _rule, mask in daily_bucket_masks(daily, thresholds):
        days = set(daily.loc[mask, "day"])
        regimes.append(("daily_bucket", bucket, days, int(mask.sum())))
    return regimes


def hourly_regime_hours(context: pd.DataFrame, thresholds: FrozenThresholds) -> list[tuple[str, str, set[pd.Timestamp], int]]:
    enriched = add_risk_columns(context, thresholds.selected_params)
    regimes = []
    for bucket, _rule, mask in hourly_bucket_masks(enriched, thresholds):
        hours = set(enriched.loc[mask, "ds"])
        regimes.append(("hourly_bucket", bucket, hours, int(mask.sum())))
    return regimes


def tail_adequacy_rows(
    frames: dict[str, pd.DataFrame],
    context: pd.DataFrame,
    thresholds: FrozenThresholds,
    *,
    split_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reference_metrics: dict[tuple[str, str, str], dict[str, float]] = {}
    regimes: list[tuple[str, str, set[pd.Timestamp], int]] = daily_regime_day_sets(context, thresholds)
    regimes.extend(hourly_regime_hours(context, thresholds))
    for spike_definition in thresholds.daily_spike_thresholds:
        _, spike_days = split_days_by_threshold(context, thresholds, spike_definition)
        for regime_type, regime, members, count in regimes:
            for method, frame in frames.items():
                sub = subset_frame_by_days(frame, members) if regime_type == "daily_bucket" else subset_frame_by_hours(frame, members)
                if sub.empty:
                    continue
                spike_count = int(pd.to_datetime(sub["ds"]).dt.floor("D").isin(spike_days).sum())
                metrics = metric_row(sub, context, thresholds, spike_definition)
                key = (regime_type, regime, spike_definition)
                if method in {"raw_only", "winsor_only"}:
                    reference_metrics[(regime_type, regime, spike_definition, method)] = metrics
                raw_metrics = reference_metrics.get((regime_type, regime, spike_definition, "raw_only"), {})
                winsor_metrics = reference_metrics.get((regime_type, regime, spike_definition, "winsor_only"), {})
                rows.append(
                    {
                        "split": split_name,
                        "regime_type": regime_type,
                        "regime": regime,
                        "spike_definition": spike_definition,
                        "method": method,
                        "count": int(count),
                        "spike_count": spike_count,
                        **metrics,
                        "width_regression_vs_raw": metrics["interval_width_98_mean"] - raw_metrics.get("interval_width_98_mean", float("nan")),
                        "width_regression_vs_winsor": metrics["interval_width_98_mean"] - winsor_metrics.get("interval_width_98_mean", float("nan")),
                        "pinball_delta_vs_raw": metrics["pinball_all"] - raw_metrics.get("pinball_all", float("nan")),
                        "q99_under_delta_vs_raw": metrics["q99_underprediction_mean"] - raw_metrics.get("q99_underprediction_mean", float("nan")),
                    }
                )
    return rows


def bootstrap_delta_ci(
    left: pd.Series,
    right: pd.Series,
    *,
    iterations: int = 120,
    seed: int = 20260513,
) -> tuple[float, float]:
    values = (left.astype(float) - right.astype(float)).dropna().to_numpy(dtype=float)
    if values.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(iterations):
        sample = rng.choice(values, size=values.size, replace=True)
        means.append(float(sample.mean()))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def pinball_series(frame: pd.DataFrame, quantiles: Iterable[float]) -> pd.Series:
    grid = prediction_grid(frame)
    y = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
    total = pd.Series(0.0, index=grid.index)
    count = 0
    for q in quantiles:
        col = quantile_column(grid, q)
        errors = y - grid[col].astype(float)
        total = total + np.maximum(float(q) * errors, (float(q) - 1.0) * errors)
        count += 1
    return total / max(count, 1)


def q99_under_by_day(frame: pd.DataFrame) -> pd.Series:
    return q99_underprediction(frame)


def policy_stability_rows(
    frames: dict[str, pd.DataFrame],
    context: pd.DataFrame,
    thresholds: FrozenThresholds,
    *,
    split_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    regimes: list[tuple[str, str, set[pd.Timestamp], int]] = daily_regime_day_sets(context, thresholds)
    regimes.extend(hourly_regime_hours(context, thresholds))
    for spike_definition in thresholds.daily_spike_thresholds:
        _, spike_days = split_days_by_threshold(context, thresholds, spike_definition)
        for bucket_type, bucket, members, count in regimes:
            subframes = {
                method: (subset_frame_by_days(frame, members) if bucket_type == "daily_bucket" else subset_frame_by_hours(frame, members))
                for method, frame in frames.items()
            }
            subframes = {method: frame for method, frame in subframes.items() if not frame.empty}
            raw = subframes.get("raw_only")
            selected = subframes.get("selected_morph")
            raw_metrics = metric_row(raw, context, thresholds, spike_definition) if raw is not None else {}
            selected_metrics = metric_row(selected, context, thresholds, spike_definition) if selected is not None else {}
            for method, frame in subframes.items():
                metrics = metric_row(frame, context, thresholds, spike_definition)
                spike_count = int(pd.to_datetime(frame["ds"]).dt.floor("D").isin(spike_days).sum())
                ci_pinball = (float("nan"), float("nan"))
                ci_q99 = (float("nan"), float("nan"))
                if raw is not None and method != "raw_only":
                    common = pd.Index(pinball_series(frame, TAIL_QUANTILES).index).intersection(pinball_series(raw, TAIL_QUANTILES).index)
                    ci_pinball = bootstrap_delta_ci(
                        pinball_series(frame, TAIL_QUANTILES).reindex(common),
                        pinball_series(raw, TAIL_QUANTILES).reindex(common),
                    )
                    common_days = q99_under_by_day(frame).index.intersection(q99_under_by_day(raw).index)
                    ci_q99 = bootstrap_delta_ci(q99_under_by_day(frame).reindex(common_days), q99_under_by_day(raw).reindex(common_days))
                rows.append(
                    {
                        "split": split_name,
                        "bucket_type": bucket_type.replace("_bucket", ""),
                        "bucket": bucket,
                        "spike_definition": spike_definition,
                        "method": method,
                        "count": int(count),
                        "spike_count": spike_count,
                        "q50_mae": metrics["q50_mae"],
                        "normal_day_q50_mae": metrics["normal_day_q50_mae"],
                        "spike_day_q50_mae": metrics["spike_day_q50_mae"],
                        "pinball_all": metrics["pinball_all"],
                        "pinball_tail": metrics["pinball_q90_q95_q99"],
                        "q99_underprediction_mean": metrics["q99_underprediction_mean"],
                        "q99_underprediction_max": metrics["q99_underprediction_max"],
                        "coverage_90": metrics["coverage_90"],
                        "coverage_98": metrics["coverage_98"],
                        "width_98_mean": metrics["interval_width_98_mean"],
                        "normal_day_width_98_mean": metrics["normal_day_width_98_mean"],
                        "delta_q50_vs_raw": metrics["q50_mae"] - raw_metrics.get("q50_mae", float("nan")),
                        "delta_pinball_vs_raw": metrics["pinball_all"] - raw_metrics.get("pinball_all", float("nan")),
                        "delta_tail_pinball_vs_raw": metrics["pinball_q90_q95_q99"] - raw_metrics.get("pinball_q90_q95_q99", float("nan")),
                        "delta_q99_under_vs_raw": metrics["q99_underprediction_mean"] - raw_metrics.get("q99_underprediction_mean", float("nan")),
                        "delta_q50_vs_selected": metrics["q50_mae"] - selected_metrics.get("q50_mae", float("nan")),
                        "delta_pinball_vs_selected": metrics["pinball_all"] - selected_metrics.get("pinball_all", float("nan")),
                        "delta_tail_pinball_vs_selected": metrics["pinball_q90_q95_q99"] - selected_metrics.get("pinball_q90_q95_q99", float("nan")),
                        "delta_q99_under_vs_selected": metrics["q99_underprediction_mean"] - selected_metrics.get("q99_underprediction_mean", float("nan")),
                        "bootstrap_ci_delta_pinball_low": ci_pinball[0],
                        "bootstrap_ci_delta_pinball_high": ci_pinball[1],
                        "bootstrap_ci_delta_q99_under_low": ci_q99[0],
                        "bootstrap_ci_delta_q99_under_high": ci_q99[1],
                    }
                )
    return rows


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def derived_feature_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    features = config.get("features", {})
    derived = features.get("derived_features", []) if isinstance(features, dict) else []
    return [item for item in derived if isinstance(item, dict)]


def build_score_deployability_audit(config_path: Path, best_params: dict[str, Any]) -> dict[str, Any]:
    config = load_yaml(config_path)
    specs = [
        spec
        for spec in derived_feature_specs(config)
        if spec.get("kind") == "spike_score_v2" and str(spec.get("name")) in RISK_COLUMNS
    ]
    score_columns = [str(spec.get("name")) for spec in specs]
    input_sources = sorted(
        {
            str(input_item.get("source"))
            for spec in specs
            for input_item in spec.get("inputs", [])
            if isinstance(input_item, dict) and input_item.get("source") is not None
        }
    )
    suspicious = [source for source in input_sources if source in {"y", "target", "residual", "future_y"} or "residual" in source]
    threshold_source = "validation_calib only" if best_params.get("threshold_source") == "validation_calib" else "unknown"
    warnings = []
    if any(source.startswith("prior_day_price") for source in input_sources):
        warnings.append("prior_day_price inputs are deployable only if based on the previous complete day.")
    if not specs:
        status = "unknown"
        blocking = ["No spike_score_v2 specs found for expected risk columns."]
    elif suspicious:
        status = "diagnostic_only"
        blocking = [f"Suspicious unavailable/leaky input sources: {suspicious}"]
    elif threshold_source != "validation_calib only":
        status = "unknown"
        blocking = ["Could not confirm Phase1.1 threshold source."]
    else:
        status = "deployable"
        blocking = []
    return {
        "status": status,
        "blocking_issues": blocking,
        "warnings": warnings,
        "evidence_files": [str(config_path), str(REPO_ROOT / "src" / "pjm_forecast" / "prepared_data.py")],
        "evidence_functions": ["FeatureSchema._spike_score_v2", "FeatureSchema._historical_percentile_score"],
        "score_columns": score_columns,
        "input_sources": input_sources,
        "threshold_source": threshold_source,
        "conclusion": (
            "score_v2 appears deployable under current code evidence."
            if status == "deployable"
            else "score_v2 deployability is not sufficient for deployable claims."
        ),
    }


def write_audit_markdown(path: Path, audit: dict[str, Any]) -> None:
    lines = [
        "# Score Deployability Audit",
        "",
        f"status: {audit['status']}",
        f"blocking_issues: {audit['blocking_issues']}",
        f"warnings: {audit['warnings']}",
        f"evidence_files: {audit['evidence_files']}",
        f"evidence_functions: {audit['evidence_functions']}",
        f"score_columns: {audit['score_columns']}",
        f"input_sources: {audit['input_sources']}",
        f"threshold_source: {audit['threshold_source']}",
        "",
        audit["conclusion"],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def classify_risk_semantics(daily_rows: pd.DataFrame, hourly_rows: pd.DataFrame, audit: dict[str, Any]) -> str:
    if audit.get("status") != "deployable":
        return "diagnostic-only"
    def high_rows(frame: pd.DataFrame, bucket: str) -> pd.DataFrame:
        return frame.loc[frame["bucket"].eq(bucket) & frame["spike_definition"].str.contains("q95")]
    daily_high = high_rows(daily_rows, "score_q90_q100")
    hourly_high = high_rows(hourly_rows, "score_q90_q100")
    daily_rate = float(daily_high["spike_rate"].max()) if not daily_high.empty else 0.0
    hourly_high_bound = float(hourly_high["wilson_high"].max()) if not hourly_high.empty else 0.0
    hourly_low_bound = float(hourly_high["wilson_low"].max()) if not hourly_high.empty else 0.0
    if hourly_low_bound > 0.5:
        return "median-shift"
    if daily_rate > 0.3 and hourly_high_bound < 0.5:
        return "sparse daily event / tail-risk"
    if hourly_high_bound < 0.5:
        return "tail-risk"
    return "ambiguous"


def choose_route(
    risk_semantics: str,
    audit: dict[str, Any],
    policy_rows: pd.DataFrame,
) -> tuple[str, str]:
    if audit.get("status") != "deployable":
        return "F. stop because score_v2 is not deployable / diagnostic-only", "Score deployability was not confirmed."
    high = policy_rows.loc[
        policy_rows["bucket"].isin(["score_q90_q100", "selected_daily_gate_ge_0.8", "selected_hourly_gate_ge_0.8"])
    ]
    hard = high.loc[high["method"].eq("hard_switch_daily")]
    if not hard.empty:
        hard_tail = float(hard["delta_tail_pinball_vs_selected"].median())
        hard_q99 = float(hard["delta_q99_under_vs_selected"].median())
        if hard_tail <= 0.0 and hard_q99 <= 0.0:
            return "B. hard_switch + calibration", "Hard-switch is stable in high-risk buckets against selected morphing."
    if "tail-risk" in risk_semantics:
        return "D. tail-only amplification / tail-only calibration", "High-risk behaves more like tail risk than median shift."
    if risk_semantics == "median-shift":
        return "B. hard_switch + calibration", "Median shift is plausible; hard-switch/raw baselines should anchor Phase2."
    return "A. raw_only + calibration", "Smooth morphing is not established as the main line."


def write_decision_report(
    path: Path,
    *,
    audit: dict[str, Any],
    daily_rows: pd.DataFrame,
    hourly_rows: pd.DataFrame,
    tail_rows: pd.DataFrame,
    policy_rows: pd.DataFrame,
) -> None:
    risk_semantics = classify_risk_semantics(daily_rows, hourly_rows, audit)
    route, reason = choose_route(risk_semantics, audit, policy_rows)
    daily_high = daily_rows.loc[daily_rows["bucket"].eq("score_q90_q100")]
    hourly_high = hourly_rows.loc[hourly_rows["bucket"].eq("score_q90_q100")]
    tail_selected = tail_rows.loc[tail_rows["method"].eq("selected_morph")]
    hard = policy_rows.loc[policy_rows["method"].eq("hard_switch_daily")]
    lines = [
        "# Focused Triage Decision Report",
        "",
        "## Executive Summary",
        "",
        f"- Score deployability verdict: `{audit['status']}`.",
        f"- High-risk semantics: `{risk_semantics}`.",
        f"- Recommended Phase2 route: `{route}`.",
        f"- Reason: {reason}",
        "",
        "## Daily Risk Bucket Calibration",
        "",
        f"- score_q90_q100 median spike_rate across definitions: {daily_high['spike_rate'].median() if not daily_high.empty else float('nan'):.4f}.",
        "",
        "## Hourly Risk Bucket Calibration",
        "",
        f"- score_q90_q100 median spike_rate across definitions: {hourly_high['spike_rate'].median() if not hourly_high.empty else float('nan'):.4f}.",
        "",
        "## Tail Adequacy",
        "",
        f"- selected_morph median q99_under_delta_vs_raw: {tail_selected['q99_under_delta_vs_raw'].median() if not tail_selected.empty else float('nan'):.4f}.",
        "",
        "## Hard-Switch Stability",
        "",
        f"- hard_switch_daily median delta_tail_pinball_vs_selected: {hard['delta_tail_pinball_vs_selected'].median() if not hard.empty else float('nan'):.4f}.",
        f"- hard_switch_daily median delta_q99_under_vs_selected: {hard['delta_q99_under_vs_selected'].median() if not hard.empty else float('nan'):.4f}.",
        "",
        "## Continue Morphing Main Line?",
        "",
        "Current smooth morphing should not remain the default main line unless it wins tail adequacy after calibration.",
        "",
        "## Phase2 Route Options",
        "",
        "- A. raw_only + calibration",
        "- B. hard_switch + calibration",
        "- C. continue smooth morphing",
        "- D. tail-only amplification / tail-only calibration",
        "- E. separate spike amplitude model",
        "- F. stop because score_v2 is not deployable / diagnostic-only",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_phase1_inputs(phase1_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    params_path = phase1_dir / "best_params.json"
    if not params_path.exists():
        raise FileNotFoundError(f"Missing Phase1.1 best_params.json: {params_path}")
    params = json.loads(params_path.read_text(encoding="utf-8"))
    input_files = params.get("input_files", {})
    if not isinstance(input_files, dict):
        raise ValueError("best_params.json input_files is missing or invalid.")
    return params, {str(key): str(value) for key, value in input_files.items()}


def load_split_frames(input_files: dict[str, str], phase1_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    feature = morph.read_feature_store(Path(input_files["feature_store"]))
    result: dict[str, dict[str, pd.DataFrame]] = {}
    for split, prefix in [("validation", "validation"), ("test", "test")]:
        winsor = morph.replace_with_raw_context(
            morph.read_prediction(Path(input_files[f"winsor_{prefix}"]), f"winsor {split}"),
            feature,
            label=f"winsor {split}",
        )
        raw = morph.replace_with_raw_context(
            morph.read_prediction(Path(input_files[f"raw_{prefix}"]), f"raw {split}"),
            feature,
            label=f"raw {split}",
        )
        result[split] = {"winsor": winsor, "raw": raw}
    return result


def params_from_dict(payload: dict[str, Any]) -> morph.CandidateParams:
    return morph.CandidateParams(
        method=str(payload["method"]),
        gate_type=str(payload["gate_type"]),
        day_threshold_quantile=payload.get("day_threshold_quantile"),
        day_threshold_value=payload.get("day_threshold_value"),
        hour_threshold_quantile=payload.get("hour_threshold_quantile"),
        hour_threshold_value=payload.get("hour_threshold_value"),
        k=float(payload.get("k", 2.0)),
        q_scale_template=str(payload.get("q_scale_template", "uniform")),
        hard_switch=bool(payload.get("hard_switch", False)),
    )


def build_method_frames(
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    *,
    selected_params: morph.CandidateParams,
    hard_switch_params: morph.CandidateParams,
    split_name: str,
    phase1_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    frames = {
        "winsor_only": winsor,
        "raw_only": raw.assign(model="raw_only"),
    }
    selected, _ = morph.apply_candidate(winsor, raw, selected_params, split_name=split_name)
    hard, _ = morph.apply_candidate(winsor, raw, hard_switch_params, split_name=split_name)
    frames["selected_morph"] = selected
    frames["hard_switch_daily"] = hard
    if phase1_dir is not None and split_name in {"validation_select", "test"}:
        suffix = "validation_select" if split_name == "validation_select" else "test"
        selected_path = phase1_dir / f"score_gated_morph_{suffix}.parquet"
        if selected_path.exists():
            selected_frame = morph.read_prediction(selected_path, f"selected {split_name}")
            selected_frame["ds"] = pd.to_datetime(selected_frame["ds"])
            missing_context = [column for column in ["y", *RISK_COLUMNS] if column not in selected_frame.columns]
            if missing_context:
                context = normalize_context(winsor)
                selected_frame = selected_frame.merge(
                    context.loc[:, ["ds", "y", *RISK_COLUMNS]],
                    on="ds",
                    how="left",
                    validate="many_to_one",
                )
                still_missing = [column for column in ["y", *RISK_COLUMNS] if column not in selected_frame.columns]
                if still_missing:
                    raise ValueError(f"selected {split_name} missing context columns after merge: {still_missing}")
            frames["selected_morph"] = selected_frame
    return frames


def best_hard_switch_params(validation_grid_path: Path) -> morph.CandidateParams:
    grid = pd.read_csv(validation_grid_path)
    subset = grid.loc[grid["method"].eq("hard_switch_daily")].sort_values(["objective", "method"])
    if subset.empty:
        raise ValueError("validation_select_metrics.csv has no hard_switch_daily row.")
    return morph.candidate_params_from_row(subset.iloc[0])


def run(args: argparse.Namespace) -> None:
    phase1_dir = Path(args.phase1_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params_payload, input_files = load_phase1_inputs(phase1_dir)
    selected_params = params_from_dict(params_payload["selected_params"])
    hard_switch_params = best_hard_switch_params(phase1_dir / "validation_select_metrics.csv")
    split_frames = load_split_frames(input_files, phase1_dir)
    winsor_val = split_frames["validation"]["winsor"]
    raw_val = split_frames["validation"]["raw"]
    winsor_calib, winsor_select = morph.split_validation_calib_select(winsor_val)
    raw_calib, raw_select = morph.split_validation_calib_select(raw_val)
    calib_context = normalize_context(winsor_calib)
    thresholds = build_frozen_thresholds(calib_context, params_payload["selected_params"])
    audit = build_score_deployability_audit(Path(args.config), {"threshold_source": params_payload.get("threshold_source")})
    write_audit_markdown(output_dir / "score_deployability_audit.md", audit)

    contexts = {
        "validation_select": normalize_context(winsor_select),
        "test": normalize_context(split_frames["test"]["winsor"]),
    }
    frames_by_split = {
        "validation_select": build_method_frames(
            winsor_select,
            raw_select,
            selected_params=selected_params,
            hard_switch_params=hard_switch_params,
            split_name="validation_select",
            phase1_dir=phase1_dir,
        ),
        "test": build_method_frames(
            split_frames["test"]["winsor"],
            split_frames["test"]["raw"],
            selected_params=selected_params,
            hard_switch_params=hard_switch_params,
            split_name="test",
            phase1_dir=phase1_dir,
        ),
    }
    daily_rows: list[dict[str, Any]] = []
    hourly_rows: list[dict[str, Any]] = []
    tail_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    for split_name, context in contexts.items():
        daily_rows.extend(daily_risk_bucket_rows(context, thresholds, split_name=split_name))
        hourly_rows.extend(hourly_risk_bucket_rows(context, thresholds, split_name=split_name))
        tail_rows.extend(tail_adequacy_rows(frames_by_split[split_name], context, thresholds, split_name=split_name))
        stability_rows.extend(policy_stability_rows(frames_by_split[split_name], context, thresholds, split_name=split_name))
    daily_df = pd.DataFrame(daily_rows)
    hourly_df = pd.DataFrame(hourly_rows)
    tail_df = pd.DataFrame(tail_rows)
    stability_df = pd.DataFrame(stability_rows)
    daily_df.to_csv(output_dir / "risk_bucket_calibration_daily.csv", index=False)
    hourly_df.to_csv(output_dir / "risk_bucket_calibration_hourly.csv", index=False)
    tail_df.to_csv(output_dir / "tail_adequacy_by_regime.csv", index=False)
    stability_df.to_csv(output_dir / "policy_stability_by_bucket.csv", index=False)
    write_decision_report(
        output_dir / "TRIAGE_DECISION_REPORT.md",
        audit=audit,
        daily_rows=daily_df,
        hourly_rows=hourly_df,
        tail_rows=tail_df,
        policy_rows=stability_df,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Focused triage for score-gated quantile morphing.")
    parser.add_argument("--phase1-dir", default=str(DEFAULT_PHASE1_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    return parser


def main() -> None:
    try:
        run(build_parser().parse_args())
    except Exception as exc:
        print(f"score_gated_quantile_morphing_triage failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
