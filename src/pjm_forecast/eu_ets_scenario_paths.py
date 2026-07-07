from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def sample_residual_copula_paths(
    quantile_predictions: pd.DataFrame,
    *,
    residual_paths: np.ndarray,
    n_paths: int,
    random_seed: int,
) -> pd.DataFrame:
    required = {"origin_ds", "horizon", "quantile", "y_pred", "y"}
    missing = required - set(quantile_predictions.columns)
    if missing:
        raise ValueError(f"Quantile predictions are missing required columns: {sorted(missing)}")
    if n_paths <= 0:
        raise ValueError("n_paths must be positive.")

    residual_matrix = np.asarray(residual_paths, dtype=float)
    if residual_matrix.ndim != 2 or residual_matrix.shape[0] == 0 or residual_matrix.shape[1] == 0:
        raise ValueError("residual_paths must be a non-empty 2D array.")

    empirical_width = np.quantile(residual_matrix, 0.9, axis=0) - np.quantile(residual_matrix, 0.1, axis=0)
    empirical_width = np.where(np.abs(empirical_width) <= 1e-12, 1.0, empirical_width)
    centered_residuals = residual_matrix - np.median(residual_matrix, axis=0)

    frame = quantile_predictions.copy()
    frame["origin_ds"] = pd.to_datetime(frame["origin_ds"], utc=False)
    frame["horizon"] = frame["horizon"].astype(int)
    frame["quantile"] = frame["quantile"].astype(float)
    rng = np.random.default_rng(int(random_seed))

    rows: list[dict[str, object]] = []
    for origin_ds, origin_group in frame.groupby("origin_ds", sort=True):
        pivot = origin_group.pivot_table(index="horizon", columns="quantile", values="y_pred", aggfunc="mean")
        truth = origin_group.groupby("horizon", sort=True)["y"].first()
        horizons = sorted(set(pivot.index.astype(int)).intersection(set(truth.index.astype(int))))
        if not horizons:
            continue
        if len(horizons) > residual_matrix.shape[1]:
            raise ValueError(
                f"Residual path width {residual_matrix.shape[1]} is shorter than forecast horizon count {len(horizons)}."
            )

        q10 = _matching_quantile_column(pivot.columns, 0.1)
        q50 = _matching_quantile_column(pivot.columns, 0.5)
        q90 = _matching_quantile_column(pivot.columns, 0.9)
        if q10 is None or q50 is None or q90 is None:
            raise ValueError("Scenario path generation requires q10, q50, and q90 predictions.")

        center = pivot.loc[horizons, q50].to_numpy(dtype=float)
        interval_width = pivot.loc[horizons, q90].to_numpy(dtype=float) - pivot.loc[horizons, q10].to_numpy(dtype=float)
        scale = interval_width / empirical_width[: len(horizons)]
        draw_indices = rng.integers(0, residual_matrix.shape[0], size=int(n_paths))

        for scenario_id, draw_index in enumerate(draw_indices):
            scenario_values = center + centered_residuals[draw_index, : len(horizons)] * scale
            for horizon_index, horizon in enumerate(horizons):
                row_source = origin_group.loc[origin_group["horizon"].astype(int).eq(int(horizon))].iloc[0]
                row = _scenario_metadata(row_source)
                row.update(
                    {
                        "origin_ds": origin_ds,
                        "horizon": int(horizon),
                        "scenario_id": int(scenario_id),
                        "y_scenario": float(scenario_values[horizon_index]),
                        "y": float(truth.loc[horizon]),
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows).sort_values(["origin_ds", "scenario_id", "horizon"]).reset_index(drop=True)


def scenario_metric_rows(scenarios: pd.DataFrame) -> pd.DataFrame:
    required = {"origin_ds", "horizon", "scenario_id", "y_scenario", "y"}
    missing = required - set(scenarios.columns)
    if missing:
        raise ValueError(f"Scenario frame is missing required columns: {sorted(missing)}")

    frame = scenarios.copy()
    frame["origin_ds"] = pd.to_datetime(frame["origin_ds"], utc=False)
    frame["horizon"] = frame["horizon"].astype(int)
    group_columns = [
        column
        for column in ["split", "model", "model_family", "feature_set", "target_mode", "seed"]
        if column in frame.columns
    ]
    grouped: Iterable[tuple[object, pd.DataFrame]]
    grouped = frame.groupby(group_columns, dropna=False, sort=True) if group_columns else [((), frame)]

    rows: list[dict[str, object]] = []
    for keys, group in grouped:
        payload = dict(zip(group_columns, keys if isinstance(keys, tuple) else (keys,)))
        nearest_distances: list[float] = []
        energy_scores: list[float] = []
        variogram_scores: list[float] = []
        for _, origin_group in group.groupby("origin_ds", sort=True):
            truth = origin_group.groupby("horizon", sort=True)["y"].first()
            scenario_matrix = origin_group.pivot_table(
                index="scenario_id",
                columns="horizon",
                values="y_scenario",
                aggfunc="mean",
            )
            horizons = [horizon for horizon in truth.index.astype(int).tolist() if horizon in scenario_matrix.columns]
            scenario_matrix = scenario_matrix.loc[:, horizons].dropna(how="any")
            if scenario_matrix.empty:
                continue
            truth_values = truth.loc[horizons].to_numpy(dtype=float)
            scenario_values = scenario_matrix.to_numpy(dtype=float)
            distances = np.linalg.norm(scenario_values - truth_values, axis=1)
            pairwise = np.linalg.norm(scenario_values[:, None, :] - scenario_values[None, :, :], axis=2)
            nearest_distances.append(float(distances.min()))
            energy_scores.append(float(distances.mean() - 0.5 * pairwise.mean()))
            variogram_scores.append(float(_variogram_score(scenario_values, truth_values)))

        rows.append(
            {
                **payload,
                "origins": int(group["origin_ds"].nunique()),
                "scenario_paths": int(group["scenario_id"].nunique()),
                "nearest_scenario_l2": float(np.mean(nearest_distances)) if nearest_distances else np.nan,
                "energy_score": float(np.mean(energy_scores)) if energy_scores else np.nan,
                "variogram_score": float(np.mean(variogram_scores)) if variogram_scores else np.nan,
            }
        )
    return pd.DataFrame(rows).reset_index(drop=True)


def _scenario_metadata(row: pd.Series) -> dict[str, object]:
    excluded = {"quantile", "y_pred", "y"}
    return {column: value for column, value in row.items() if column not in excluded}


def _matching_quantile_column(columns: pd.Index, target: float) -> float | None:
    for column in columns:
        if isinstance(column, (float, int)) and np.isclose(float(column), target):
            return float(column)
    return None


def _variogram_score(scenario_values: np.ndarray, truth_values: np.ndarray, power: float = 0.5) -> float:
    horizon_count = truth_values.shape[0]
    if horizon_count < 2:
        return np.nan
    total = 0.0
    pair_count = 0
    for left in range(horizon_count):
        for right in range(left + 1, horizon_count):
            truth_variation = abs(truth_values[left] - truth_values[right]) ** power
            scenario_variation = np.mean(np.abs(scenario_values[:, left] - scenario_values[:, right]) ** power)
            total += float((truth_variation - scenario_variation) ** 2)
            pair_count += 1
    return total / pair_count
