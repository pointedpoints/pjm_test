from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


FORECAST_GRID_CANDIDATES = ("origin_ds", "target_ds", "ds", "horizon")


def benjamini_hochberg(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=float)
    if p.size == 0:
        return np.asarray([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    ranks = np.arange(1, len(p) + 1, dtype=float)
    adjusted = ranked * len(p) / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def validation_weights(metrics: pd.DataFrame, *, split: str = "validation", by_horizon: bool = False) -> pd.DataFrame:
    required = {"split", "model", "horizon", "mae"}
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Metrics frame is missing required columns: {sorted(missing)}")

    frame = metrics.loc[metrics["split"].astype(str).eq(split)].copy()
    if frame.empty:
        raise ValueError(f"No metrics rows available for split={split!r}.")
    if by_horizon:
        frame = frame.loc[frame["horizon"].astype(str).ne("overall")].copy()
        group_columns = ["horizon", "model"]
        normalize_columns = ["horizon"]
    else:
        frame = frame.loc[frame["horizon"].astype(str).eq("overall")].copy()
        group_columns = ["model"]
        normalize_columns: list[str] = []
    if frame.empty:
        raise ValueError("No eligible metrics rows remain for validation weighting.")

    scored = frame.groupby(group_columns, as_index=False)["mae"].mean()
    scored["inverse_mae"] = 1.0 / scored["mae"].clip(lower=1e-12)
    if normalize_columns:
        scored["weight"] = scored["inverse_mae"] / scored.groupby(normalize_columns)["inverse_mae"].transform("sum")
    else:
        scored["weight"] = scored["inverse_mae"] / scored["inverse_mae"].sum()
    columns = [*normalize_columns, "model", "mae", "weight"]
    return scored.loc[:, columns].sort_values(columns[:-1]).reset_index(drop=True)


def _fit_simplex_mae_weights(y: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    try:
        from scipy.optimize import linprog
    except ImportError as exc:
        raise ImportError("scipy is required for constrained horizon stacking.") from exc

    y = np.asarray(y, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if predictions.ndim != 2 or predictions.shape[0] != len(y):
        raise ValueError("Prediction matrix must be shaped as n_obs x n_models.")
    n_obs, n_models = predictions.shape
    if n_obs == 0 or n_models == 0:
        raise ValueError("Cannot fit stacking weights on an empty matrix.")

    objective = np.r_[np.zeros(n_models), np.full(n_obs, 1.0 / n_obs)]
    upper_rows = []
    upper_bounds = []
    for row, target in zip(predictions, y):
        slack = np.zeros(n_obs)
        slack[len(upper_rows) // 2] = -1.0
        upper_rows.append(np.r_[row, slack])
        upper_bounds.append(float(target))
        upper_rows.append(np.r_[-row, slack])
        upper_bounds.append(float(-target))
    equality = np.zeros((1, n_models + n_obs))
    equality[0, :n_models] = 1.0
    result = linprog(
        objective,
        A_ub=np.vstack(upper_rows),
        b_ub=np.asarray(upper_bounds, dtype=float),
        A_eq=equality,
        b_eq=np.asarray([1.0]),
        bounds=[(0.0, 1.0)] * n_models + [(0.0, None)] * n_obs,
        method="highs",
    )
    if not result.success:
        raise ValueError(f"Constrained stacking optimization failed: {result.message}")
    weights = np.asarray(result.x[:n_models], dtype=float)
    weights[np.abs(weights) < 1e-12] = 0.0
    weight_sum = weights.sum()
    if weight_sum <= 0.0:
        raise ValueError("Constrained stacking produced zero total weight.")
    return weights / weight_sum


def constrained_horizon_stacking_weights(
    predictions: pd.DataFrame,
    *,
    split: str = "validation",
    candidate_models: Iterable[str] | None = None,
    min_models: int = 2,
) -> pd.DataFrame:
    required = {"split", "model", "horizon", "y", "y_pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions frame is missing required columns: {sorted(missing)}")

    frame = _normalise_prediction_grid(predictions)
    frame = frame.loc[frame["split"].astype(str).eq(split)].copy()
    if candidate_models is not None:
        allowed = set(candidate_models)
        frame = frame.loc[frame["model"].astype(str).isin(allowed)].copy()
    if frame.empty:
        raise ValueError(f"No prediction rows available for split={split!r}.")

    model_families = (
        frame.dropna(subset=["model_family"]).groupby("model")["model_family"].first().astype(str).to_dict()
        if "model_family" in frame.columns
        else {}
    )
    rows: list[dict[str, object]] = []
    grid_columns = ["origin_ds", "target_ds", "ds", "horizon"]
    for horizon, group in frame.groupby("horizon", sort=True):
        pivot = group.pivot_table(index=grid_columns, columns="model", values="y_pred", aggfunc="mean")
        truth = group.groupby(grid_columns, dropna=False, sort=True)["y"].first()
        aligned = pivot.join(truth.rename("y"), how="inner").dropna()
        model_columns = [column for column in aligned.columns if column != "y"]
        if len(model_columns) < min_models or aligned.empty:
            continue
        y = aligned["y"].to_numpy(dtype=float)
        matrix = aligned.loc[:, model_columns].to_numpy(dtype=float)
        weights = _fit_simplex_mae_weights(y, matrix)
        stacked = matrix @ weights
        stacked_mae = float(np.abs(stacked - y).mean())
        for model, weight, model_predictions in zip(model_columns, weights, matrix.T):
            rows.append(
                {
                    "horizon": f"h{int(horizon)}",
                    "model": str(model),
                    "model_family": model_families.get(str(model), ""),
                    "weight": float(weight),
                    "base_mae": float(np.abs(model_predictions - y).mean()),
                    "stacked_mae": stacked_mae,
                    "rows": int(len(aligned)),
                    "weight_type": "constrained_horizon_mae",
                }
            )
    if not rows:
        raise ValueError("No horizon had enough aligned models to fit constrained stacking weights.")
    return pd.DataFrame(rows).sort_values(["horizon", "model"]).reset_index(drop=True)


def stacking_weight_diagnostics(weights: pd.DataFrame) -> pd.DataFrame:
    if not {"horizon", "model", "weight"} <= set(weights.columns):
        raise ValueError("Weights frame must contain horizon, model, and weight columns.")
    rows = []
    for horizon, group in weights.groupby("horizon", sort=True):
        values = group["weight"].astype(float).to_numpy()
        top = group.sort_values("weight", ascending=False).iloc[0]
        rows.append(
            {
                "horizon": horizon,
                "n_models": int(len(group)),
                "top_model": str(top["model"]),
                "max_weight": float(values.max()),
                "effective_model_count": float(1.0 / np.square(values).sum()) if np.square(values).sum() > 0.0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _normalise_prediction_grid(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    for column in ["origin_ds", "target_ds", "ds"]:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], utc=False)
    if "target_ds" in frame.columns:
        frame["ds"] = frame["target_ds"]
    elif "ds" in frame.columns:
        frame["target_ds"] = frame["ds"]
    if "origin_ds" not in frame.columns:
        frame["origin_ds"] = pd.NaT
    if "origin_y" not in frame.columns:
        frame["origin_y"] = np.nan
    return frame


def build_constrained_horizon_stacking_ensemble(
    predictions: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    split: str,
    model_name: str = "ensemble_constrained_horizon_mae",
    min_models: int = 2,
    min_model_families: int = 2,
) -> pd.DataFrame:
    return build_weighted_ensemble(
        predictions,
        weights,
        split=split,
        model_name=model_name,
        min_models=min_models,
        min_model_families=min_model_families,
    )


def build_weighted_ensemble(
    predictions: pd.DataFrame,
    weights: pd.DataFrame,
    *,
    split: str,
    model_name: str,
    min_models: int = 2,
    min_model_families: int = 2,
) -> pd.DataFrame:
    required = {"split", "model", "horizon", "y", "y_pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions frame is missing required columns: {sorted(missing)}")
    if not {"model", "weight"} <= set(weights.columns):
        raise ValueError("Weights frame must contain model and weight columns.")

    frame = _normalise_prediction_grid(predictions)
    frame = frame.loc[frame["split"].astype(str).eq(split)].copy()
    if frame.empty:
        raise ValueError(f"No predictions rows available for split={split!r}.")

    weight_frame = weights.copy()
    if "horizon" in weight_frame.columns and weight_frame["horizon"].astype(str).ne("overall").any():
        frame["horizon_label"] = "h" + frame["horizon"].astype(int).astype(str)
        merged = frame.merge(
            weight_frame.rename(columns={"horizon": "horizon_label"}),
            on=["model", "horizon_label"],
            how="inner",
            suffixes=("", "_weight"),
        )
    else:
        merged = frame.merge(weight_frame.loc[:, ["model", "weight"]], on="model", how="inner")
    if merged.empty:
        raise ValueError("No prediction rows matched the supplied ensemble weights.")

    rows: list[dict[str, object]] = []
    grid_columns = ["origin_ds", "target_ds", "ds", "horizon"]
    for keys, group in merged.groupby(grid_columns, dropna=False, sort=True):
        n_models = int(group["model"].nunique())
        if n_models < min_models:
            continue
        n_model_families = int(group["model_family"].nunique()) if "model_family" in group.columns else n_models
        if n_model_families < min_model_families:
            continue
        weight_sum = float(group["weight"].sum())
        if weight_sum <= 0.0:
            continue
        y_pred = float((group["y_pred"].astype(float) * group["weight"].astype(float)).sum() / weight_sum)
        origin_ds, target_ds, ds, horizon = keys
        rows.append(
            {
                "origin_ds": origin_ds,
                "target_ds": target_ds,
                "ds": ds,
                "horizon": int(horizon),
                "origin_y": float(group["origin_y"].dropna().iloc[0]) if group["origin_y"].notna().any() else np.nan,
                "y": float(group["y"].iloc[0]),
                "y_pred": y_pred,
                "model": model_name,
                "model_family": "ensemble",
                "feature_set": "validation_weighted",
                "split": split,
                "seed": -1,
                "n_models": n_models,
                "n_model_families": n_model_families,
            }
        )
    return pd.DataFrame(rows).sort_values(["ds", "horizon"]).reset_index(drop=True)


def metric_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    if "origin_y" not in frame.columns:
        frame["origin_y"] = np.nan
    rows: list[dict[str, object]] = []
    group_columns = [
        column
        for column in ["split", "model", "model_family", "feature_set", "target_mode", "seed", "train_window_rows"]
        if column in frame.columns
    ]
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        payload = dict(zip(group_columns, keys if isinstance(keys, tuple) else (keys,)))
        rows.append({**payload, "horizon": "overall", **_metric_payload(group)})
        for horizon, horizon_group in group.groupby("horizon", sort=True):
            rows.append({**payload, "horizon": f"h{int(horizon)}", **_metric_payload(horizon_group)})
    return pd.DataFrame(rows)


def _metric_payload(frame: pd.DataFrame) -> dict[str, object]:
    errors = frame["y_pred"].astype(float) - frame["y"].astype(float)
    denominator = frame["y_pred"].abs() + frame["y"].abs()
    relative_denominator = frame["y"].abs().replace(0.0, np.nan)
    persistence_errors = frame["origin_y"].astype(float) - frame["y"].astype(float)
    persistence_mae = float(persistence_errors.abs().mean()) if persistence_errors.notna().any() else np.nan
    persistence_rmse = float(sqrt(float((persistence_errors**2).mean()))) if persistence_errors.notna().any() else np.nan
    mae = float(errors.abs().mean())
    rmse = float(sqrt(float((errors**2).mean())))
    actual_direction = np.sign(frame["y"].astype(float) - frame["origin_y"].astype(float))
    predicted_direction = np.sign(frame["y_pred"].astype(float) - frame["origin_y"].astype(float))
    direction_mask = actual_direction.ne(0.0) & actual_direction.notna() & predicted_direction.notna()
    skill_mae = 1.0 - mae / persistence_mae if pd.notna(persistence_mae) and persistence_mae > 0.0 else np.nan
    skill_rmse = 1.0 - rmse / persistence_rmse if pd.notna(persistence_rmse) and persistence_rmse > 0.0 else np.nan
    return {
        "rows": int(len(frame)),
        "mae": mae,
        "rmse": rmse,
        "smape": float((2.0 * errors.abs() / denominator.replace(0.0, np.nan)).mean() * 100.0),
        "relative_abs_error_pct": float((errors.abs() / relative_denominator).mean() * 100.0),
        "persistence_mae": persistence_mae,
        "persistence_rmse": persistence_rmse,
        "skill_mae_vs_persistence": float(skill_mae) if pd.notna(skill_mae) else np.nan,
        "skill_rmse_vs_persistence": float(skill_rmse) if pd.notna(skill_rmse) else np.nan,
        "direction_accuracy": float((actual_direction[direction_mask] == predicted_direction[direction_mask]).mean())
        if direction_mask.any()
        else np.nan,
    }


def build_persistence_predictions(predictions: pd.DataFrame, *, model_name: str = "persistence") -> pd.DataFrame:
    required = {"split", "horizon", "y", "origin_y"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions frame is missing required columns for persistence baseline: {sorted(missing)}")

    frame = _normalise_prediction_grid(predictions)
    frame = frame.dropna(subset=["origin_y", "y"]).copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "origin_ds",
                "target_ds",
                "ds",
                "horizon",
                "origin_y",
                "y",
                "y_pred",
                "model",
                "model_family",
                "feature_set",
                "split",
                "seed",
            ]
        )

    grid_columns = ["split", "origin_ds", "target_ds", "ds", "horizon"]
    rows = []
    for keys, group in frame.groupby(grid_columns, dropna=False, sort=True):
        split, origin_ds, target_ds, ds, horizon = keys
        rows.append(
            {
                "origin_ds": origin_ds,
                "target_ds": target_ds,
                "ds": ds,
                "horizon": int(horizon),
                "origin_y": float(group["origin_y"].iloc[0]),
                "y": float(group["y"].iloc[0]),
                "y_pred": float(group["origin_y"].iloc[0]),
                "model": model_name,
                "model_family": "naive",
                "feature_set": "persistence",
                "split": split,
                "seed": -1,
            }
        )
    return pd.DataFrame(rows).sort_values(["split", "ds", "horizon"]).reset_index(drop=True)


def fit_h1_move_gate(
    predictions: pd.DataFrame,
    *,
    split: str = "validation",
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    required = {"split", "model", "horizon", "origin_y", "y", "y_pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions frame is missing required columns for h1 move gate: {sorted(missing)}")

    frame = predictions.loc[
        predictions["split"].astype(str).eq(split) & predictions["horizon"].astype(int).eq(1)
    ].copy()
    frame = frame.dropna(subset=["origin_y", "y", "y_pred"])
    if frame.empty:
        raise ValueError(f"No h1 prediction rows available for split={split!r}.")

    rows: list[dict[str, object]] = []
    metadata_columns = [column for column in ("model_family", "feature_set", "target_mode", "seed", "train_window_rows") if column in frame.columns]
    for model, group in frame.groupby("model", sort=True):
        candidate_thresholds = _h1_gate_thresholds(group, thresholds)
        scored = []
        predicted_move = group["y_pred"].astype(float) - group["origin_y"].astype(float)
        persistence_pred = group["origin_y"].astype(float)
        raw_pred = group["y_pred"].astype(float)
        y = group["y"].astype(float)
        raw_mae = float((raw_pred - y).abs().mean())
        persistence_mae = float((persistence_pred - y).abs().mean())

        for threshold in candidate_thresholds:
            use_persistence = predicted_move.abs() < float(threshold)
            gated_pred = raw_pred.mask(use_persistence, persistence_pred)
            scored.append(
                {
                    "threshold": float(threshold),
                    "validation_mae": float((gated_pred - y).abs().mean()),
                    "gated_share": float(use_persistence.mean()),
                }
            )

        best = sorted(scored, key=lambda row: (row["validation_mae"], row["threshold"]))[0]
        row: dict[str, object] = {
            "model": model,
            "threshold": best["threshold"],
            "validation_mae": best["validation_mae"],
            "raw_validation_mae": raw_mae,
            "validation_persistence_mae": persistence_mae,
            "validation_skill_mae_vs_persistence": 1.0 - best["validation_mae"] / persistence_mae
            if persistence_mae > 0.0
            else np.nan,
            "raw_validation_skill_mae_vs_persistence": 1.0 - raw_mae / persistence_mae if persistence_mae > 0.0 else np.nan,
            "gated_share": best["gated_share"],
            "split": split,
            "horizon": "h1",
        }
        for column in metadata_columns:
            row[column] = group[column].iloc[0]
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["validation_mae", "model"]).reset_index(drop=True)


def _h1_gate_thresholds(group: pd.DataFrame, thresholds: Sequence[float] | None) -> list[float]:
    if thresholds is not None:
        values = [float(threshold) for threshold in thresholds]
    else:
        moves = (group["y_pred"].astype(float) - group["origin_y"].astype(float)).abs().dropna()
        quantiles = moves.quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).tolist()
        values = [0.0, *quantiles, float("inf")]
    return sorted({value for value in values if value >= 0.0})


def apply_h1_move_gate(
    predictions: pd.DataFrame,
    gate: pd.DataFrame,
    *,
    split: str = "test",
    model_suffix: str = "_h1_move_gate",
) -> pd.DataFrame:
    required_predictions = {"split", "model", "horizon", "origin_y", "y", "y_pred"}
    missing_predictions = required_predictions - set(predictions.columns)
    if missing_predictions:
        raise ValueError(f"Predictions frame is missing required columns for h1 move gate: {sorted(missing_predictions)}")
    if not {"model", "threshold"} <= set(gate.columns):
        raise ValueError("Gate frame must contain model and threshold columns.")

    frame = predictions.loc[
        predictions["split"].astype(str).eq(split) & predictions["horizon"].astype(int).eq(1)
    ].copy()
    if frame.empty:
        return frame
    frame = frame.merge(gate.loc[:, ["model", "threshold"]], on="model", how="inner")
    if frame.empty:
        return frame

    predicted_move = frame["y_pred"].astype(float) - frame["origin_y"].astype(float)
    frame["base_model"] = frame["model"]
    frame["raw_y_pred"] = frame["y_pred"].astype(float)
    frame["gate_applied"] = predicted_move.abs() < frame["threshold"].astype(float)
    frame["y_pred"] = frame["raw_y_pred"].mask(frame["gate_applied"], frame["origin_y"].astype(float))
    frame["model"] = frame["base_model"].astype(str) + model_suffix
    frame["model_family"] = "h1_move_gate"
    sort_columns = [column for column in ("ds", "model") if column in frame.columns]
    if sort_columns:
        frame = frame.sort_values(sort_columns)
    return frame.reset_index(drop=True)


def lag_copy_diagnostics(predictions: pd.DataFrame, *, thresholds: tuple[float, ...] = (0.05, 0.10)) -> pd.DataFrame:
    frame = predictions.copy()
    if "origin_y" not in frame.columns:
        frame["origin_y"] = np.nan
    frame = frame.dropna(subset=["origin_y", "y", "y_pred"]).copy()
    if frame.empty:
        return pd.DataFrame()

    group_columns = [column for column in ["split", "model", "model_family", "feature_set", "seed"] if column in frame.columns]
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        payload = dict(zip(group_columns, keys if isinstance(keys, tuple) else (keys,)))
        actual_move = group["y"].astype(float) - group["origin_y"].astype(float)
        predicted_move = group["y_pred"].astype(float) - group["origin_y"].astype(float)
        row = {
            **payload,
            "rows": int(len(group)),
            "mean_abs_predicted_move": float(predicted_move.abs().mean()),
            "mean_abs_actual_move": float(actual_move.abs().mean()),
            "predicted_to_actual_move_ratio": float(predicted_move.abs().mean() / actual_move.abs().mean())
            if actual_move.abs().mean() > 0.0
            else np.nan,
            "mean_signed_predicted_move": float(predicted_move.mean()),
            "mean_signed_actual_move": float(actual_move.mean()),
        }
        for threshold in thresholds:
            label = f"{float(threshold):.2f}"
            row[f"near_origin_share_abs_le_{label}"] = float((predicted_move.abs() <= float(threshold)).mean())
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def regime_diagnostics(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    if "origin_y" not in frame.columns:
        frame["origin_y"] = np.nan
    frame = frame.dropna(subset=["origin_y", "y", "y_pred"]).copy()
    if frame.empty:
        return pd.DataFrame()
    frame["abs_move"] = (frame["y"].astype(float) - frame["origin_y"].astype(float)).abs()
    valid_moves = frame["abs_move"].dropna()
    if valid_moves.empty:
        return pd.DataFrame()
    low_cut, high_cut = valid_moves.quantile([1 / 3, 2 / 3]).tolist()
    frame["move_regime"] = np.select(
        [frame["abs_move"] <= low_cut, frame["abs_move"] >= high_cut],
        ["low_abs_move", "high_abs_move"],
        default="mid_abs_move",
    )
    frame["direction_regime"] = np.where(frame["y"].astype(float) >= frame["origin_y"].astype(float), "up", "down")
    rows = []
    for regime_column in ["move_regime", "direction_regime"]:
        for keys, group in frame.groupby(["split", "model", regime_column], dropna=False, sort=True):
            split, model, regime = keys
            rows.append({"split": split, "model": model, "regime_type": regime_column, "regime": regime, **_metric_payload(group)})
    return pd.DataFrame(rows)


def granger_like_first_difference_tests(
    frame: pd.DataFrame,
    *,
    target_column: str = "y",
    max_lag: int = 5,
    candidate_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    try:
        from scipy.stats import f as f_distribution
    except ImportError:
        return pd.DataFrame()

    data = frame.copy()
    data["ds"] = pd.to_datetime(data["ds"], utc=False)
    data = data.sort_values("ds").reset_index(drop=True)
    numeric_columns = [
        column
        for column in data.columns
        if column not in {"unique_id", "ds", "split", target_column}
        and pd.api.types.is_numeric_dtype(data[column])
    ]
    if candidate_columns is not None:
        allowed = set(candidate_columns)
        numeric_columns = [column for column in numeric_columns if column in allowed]

    rows: list[dict[str, object]] = []
    target_diff = data[target_column].astype(float).diff()
    for column in numeric_columns:
        exog_diff = data[column].astype(float).diff()
        for lag in range(1, max_lag + 1):
            rows.append(_granger_row(target_diff, exog_diff, source=column, target=target_column, lag=lag, direction="feature_to_carbon", f_distribution=f_distribution))
            rows.append(_granger_row(exog_diff, target_diff, source=target_column, target=column, lag=lag, direction="carbon_to_feature", f_distribution=f_distribution))
    result = pd.DataFrame([row for row in rows if row])
    if result.empty:
        return result
    result["q_value"] = benjamini_hochberg(result["p_value"].to_numpy(dtype=float))
    return result.sort_values(["q_value", "p_value", "direction", "source", "lag"]).reset_index(drop=True)


def _granger_row(
    target_diff: pd.Series,
    source_diff: pd.Series,
    *,
    source: str,
    target: str,
    lag: int,
    direction: str,
    f_distribution,
) -> dict[str, object]:
    payload = pd.DataFrame({"target": target_diff})
    for offset in range(1, lag + 1):
        payload[f"target_lag{offset}"] = target_diff.shift(offset)
        payload[f"source_lag{offset}"] = source_diff.shift(offset)
    payload = payload.dropna()
    if len(payload) <= 2 * lag + 2:
        return {}
    y = payload["target"].to_numpy(dtype=float)
    restricted_x = np.column_stack([np.ones(len(payload)), *[payload[f"target_lag{offset}"].to_numpy(dtype=float) for offset in range(1, lag + 1)]])
    unrestricted_x = np.column_stack(
        [
            restricted_x,
            *[payload[f"source_lag{offset}"].to_numpy(dtype=float) for offset in range(1, lag + 1)],
        ]
    )
    restricted_resid = y - restricted_x @ np.linalg.lstsq(restricted_x, y, rcond=None)[0]
    unrestricted_resid = y - unrestricted_x @ np.linalg.lstsq(unrestricted_x, y, rcond=None)[0]
    rss_restricted = float(np.square(restricted_resid).sum())
    rss_unrestricted = float(np.square(unrestricted_resid).sum())
    df_num = lag
    df_den = len(y) - unrestricted_x.shape[1]
    if df_den <= 0 or rss_unrestricted <= 0.0:
        return {}
    statistic = ((rss_restricted - rss_unrestricted) / df_num) / (rss_unrestricted / df_den)
    p_value = float(f_distribution.sf(max(statistic, 0.0), df_num, df_den))
    return {
        "direction": direction,
        "source": source,
        "target": target,
        "lag": lag,
        "f_stat": float(statistic),
        "p_value": p_value,
        "n_obs": int(len(y)),
    }


def discover_csvs(root: Path, suffixes: tuple[str, ...]) -> list[Path]:
    paths = []
    for path in root.rglob("*.csv"):
        if any(path.name.endswith(suffix) for suffix in suffixes):
            paths.append(path)
    return sorted(set(paths))


def load_prediction_batch(root: Path) -> pd.DataFrame:
    paths = discover_csvs(root, ("predictions.csv", "_predictions.csv"))
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if {"y", "y_pred", "model", "split"} <= set(frame.columns):
            frame["source_path"] = str(path)
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No prediction CSVs found under {root}.")
    return pd.concat(frames, ignore_index=True)


def load_metric_batch(root: Path, predictions: pd.DataFrame) -> pd.DataFrame:
    paths = [
        path
        for path in discover_csvs(root, ("metrics.csv", "_metrics.csv"))
        if path.name != "overall_metrics.csv"
    ]
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if {"model", "horizon", "mae"} <= set(frame.columns):
            if "split" not in frame.columns and "split" in predictions.columns:
                frame["split"] = "unknown"
            frame["source_path"] = str(path)
            frames.append(frame)
    if frames:
        return pd.concat(frames, ignore_index=True)
    return metric_rows(predictions)
