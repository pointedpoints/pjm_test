from __future__ import annotations

import numpy as np
import pandas as pd


def quality_zone_rows(
    metrics: pd.DataFrame,
    *,
    baseline_model: str,
    pinball_tolerance: float = 0.01,
    min_coverage: float = 0.75,
    max_coverage: float = 0.85,
    max_crossing_rate: float = 0.02,
) -> pd.DataFrame:
    required = {
        "split",
        "model",
        "horizon",
        "mean_pinball_loss",
        "winkler_score_0.10_0.90",
        "coverage_0.10_0.90",
        "quantile_crossing_rate",
    }
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Metrics are missing required columns: {sorted(missing)}")

    frame = metrics.copy()
    baseline = frame.loc[
        frame["model"].eq(baseline_model),
        ["split", "horizon", "mean_pinball_loss", "winkler_score_0.10_0.90"],
    ].rename(
        columns={
            "mean_pinball_loss": "baseline_pinball_loss",
            "winkler_score_0.10_0.90": "baseline_winkler_score_0.10_0.90",
        }
    )
    joined = frame.merge(baseline, on=["split", "horizon"], how="left")
    joined["pinball_skill_vs_baseline"] = 1.0 - joined["mean_pinball_loss"] / joined["baseline_pinball_loss"]
    joined["winkler_skill_vs_baseline"] = (
        1.0 - joined["winkler_score_0.10_0.90"] / joined["baseline_winkler_score_0.10_0.90"]
    )
    joined["is_quality_zone"] = (
        joined["split"].eq("validation")
        & joined["model"].ne(baseline_model)
        & joined["pinball_skill_vs_baseline"].ge(-pinball_tolerance)
        & joined["winkler_skill_vs_baseline"].gt(0.0)
        & joined["coverage_0.10_0.90"].between(min_coverage, max_coverage)
        & joined["quantile_crossing_rate"].le(max_crossing_rate)
    )
    return joined.reset_index(drop=True)


def add_regime_labels(predictions: pd.DataFrame, origin_features: pd.DataFrame) -> pd.DataFrame:
    required_predictions = {"origin_ds"}
    required_features = {"ds", "origin_volatility_20", "origin_trend_20"}
    missing_predictions = required_predictions - set(predictions.columns)
    missing_features = required_features - set(origin_features.columns)
    if missing_predictions:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing_predictions)}")
    if missing_features:
        raise ValueError(f"Origin features are missing required columns: {sorted(missing_features)}")

    left = predictions.copy()
    left["origin_ds"] = pd.to_datetime(left["origin_ds"], utc=False)
    right = origin_features.loc[:, ["ds", "origin_volatility_20", "origin_trend_20"]].copy()
    right["ds"] = pd.to_datetime(right["ds"], utc=False)
    merged = left.merge(right, left_on="origin_ds", right_on="ds", how="left").drop(columns=["ds"])

    volatility = merged["origin_volatility_20"].astype(float)
    trend = merged["origin_trend_20"].astype(float)
    low_volatility, high_volatility = volatility.quantile([1.0 / 3.0, 2.0 / 3.0])
    merged["volatility_regime"] = np.select(
        [volatility <= low_volatility, volatility >= high_volatility],
        ["low_vol", "high_vol"],
        default="mid_vol",
    )
    merged["trend_regime"] = np.select(
        [trend < 0.0, trend > 0.0],
        ["down_trend", "up_trend"],
        default="flat_trend",
    )
    return merged
