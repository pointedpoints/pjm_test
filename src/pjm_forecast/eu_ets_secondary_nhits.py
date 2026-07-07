from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from pjm_forecast.evaluation.metrics import compute_metrics
from pjm_forecast.eu_ets_secondary_preprocessing import FUTR_EXOG_COLUMNS, HIST_EXOG_COLUMNS
from pjm_forecast.model_io import save_model_snapshot_bundle
from pjm_forecast.models.nbeatsx import NBEATSxModel
from pjm_forecast.models.nhits import NHITSModel
from pjm_forecast.prediction_contract import normalize_model_prediction_output
from pjm_forecast.prepared_data import prediction_metadata


CARBON_MODEL_START = pd.Timestamp("2000-01-01")


@dataclass(frozen=True)
class CarbonNHITSConfig:
    model_family: str = "nhits"
    horizon: int = 5
    input_size: int = 35
    max_steps: int = 600
    learning_rate: float = 5e-4
    batch_size: int = 16
    dropout_prob_theta: float = 0.05
    scaler_type: str = "identity"
    target_transform: str = "asinh_q95"
    exog_scaler: str = "zscore"
    loss_name: str = "mae"
    loss_delta: float = 1.0
    direction_loss_weight: float = 0.0
    direction_loss_scale: float = 1.0
    quantiles: tuple[float, ...] = ()
    quantile_weights: tuple[float, ...] = ()
    quantile_deltas: tuple[float, ...] = ()
    monotonicity_penalty: float = 0.0
    early_stop_patience_steps: int = 20
    val_check_steps: int = 25
    validation_size: int = 60
    windows_batch_size: int = 256
    random_seed: int = 7
    stack_types: tuple[str, ...] = ("identity", "identity", "identity")
    n_blocks: tuple[int, ...] = (1, 1, 1)
    n_pool_kernel_size: tuple[int, ...] = (2, 2, 1)
    n_freq_downsample: tuple[int, ...] = (4, 2, 1)
    mlp_units: tuple[tuple[int, int], ...] = ((256, 256), (256, 256), (256, 256))
    ensemble_aggregation: str = "mean"
    ensemble_members: tuple[dict[str, Any], ...] = ({"seed_offset": 0},)
    hist_exog_columns: tuple[str, ...] | None = None
    futr_exog_columns: tuple[str, ...] | None = None


CarbonNeuralConfig = CarbonNHITSConfig


def make_regular_neuralforecast_frame(frame: pd.DataFrame) -> pd.DataFrame:
    regular = frame.copy()
    regular["actual_ds"] = pd.to_datetime(regular["ds"], utc=False).dt.normalize()
    regular = regular.sort_values("actual_ds").reset_index(drop=True)
    regular["ds"] = pd.date_range(CARBON_MODEL_START, periods=len(regular), freq="D")
    return regular


def training_frame_for_split(frame: pd.DataFrame, *, split: str) -> pd.DataFrame:
    if split == "validation":
        train = frame.loc[frame["split"] == "train"].copy()
    elif split == "test":
        train = frame.loc[frame["split"].isin(["train", "validation"])].copy()
    else:
        raise ValueError(f"Unsupported split: {split}")
    return train.reset_index(drop=True)


def evaluation_origins(frame: pd.DataFrame, *, split: str, horizon: int) -> pd.DataFrame:
    split_rows = frame.loc[frame["split"] == split].copy()
    if split_rows.empty:
        raise ValueError(f"No rows available for split={split!r}.")
    max_model_ds = pd.Timestamp(frame["ds"].max()) - pd.Timedelta(days=horizon)
    eligible = split_rows.loc[split_rows["ds"] <= max_model_ds].copy()
    if eligible.empty:
        raise ValueError(f"No eligible forecast origins remain for split={split!r} and horizon={horizon}.")
    return eligible.reset_index(drop=True)


def _resolved_exog_columns(config: CarbonNeuralConfig) -> tuple[list[str], list[str]]:
    hist_exog_columns = list(config.hist_exog_columns) if config.hist_exog_columns is not None else list(HIST_EXOG_COLUMNS)
    futr_exog_columns = list(config.futr_exog_columns) if config.futr_exog_columns is not None else list(FUTR_EXOG_COLUMNS)
    return hist_exog_columns, futr_exog_columns


def build_nhits_model(config: CarbonNHITSConfig) -> NHITSModel:
    hist_exog_columns, futr_exog_columns = _resolved_exog_columns(config)
    return NHITSModel(
        h=config.horizon,
        freq="D",
        input_size=config.input_size,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        dropout_prob_theta=config.dropout_prob_theta,
        scaler_type=config.scaler_type,
        stack_types=list(config.stack_types),
        n_blocks=list(config.n_blocks),
        mlp_units=[list(units) for units in config.mlp_units],
        n_pool_kernel_size=list(config.n_pool_kernel_size),
        n_freq_downsample=list(config.n_freq_downsample),
        futr_exog_list=futr_exog_columns,
        hist_exog_list=hist_exog_columns,
        target_transform=config.target_transform,
        exog_scaler=config.exog_scaler,
        loss_name=config.loss_name,
        loss_delta=config.loss_delta,
        direction_loss_weight=config.direction_loss_weight,
        direction_loss_scale=config.direction_loss_scale,
        quantiles=list(config.quantiles),
        quantile_weights=list(config.quantile_weights),
        quantile_deltas=list(config.quantile_deltas),
        monotonicity_penalty=config.monotonicity_penalty,
        early_stop_patience_steps=config.early_stop_patience_steps,
        val_check_steps=config.val_check_steps,
        validation_size=config.validation_size,
        windows_batch_size=config.windows_batch_size,
        ensemble_aggregation=config.ensemble_aggregation,
        ensemble_members=list(config.ensemble_members),
        random_seed=config.random_seed,
        name="nhits",
    )


def build_nbeatsx_model(config: CarbonNeuralConfig) -> NBEATSxModel:
    hist_exog_columns, futr_exog_columns = _resolved_exog_columns(config)
    return NBEATSxModel(
        h=config.horizon,
        freq="D",
        input_size=config.input_size,
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        dropout_prob_theta=config.dropout_prob_theta,
        scaler_type=config.scaler_type,
        stack_types=list(config.stack_types),
        n_blocks=list(config.n_blocks),
        mlp_units=[list(units) for units in config.mlp_units],
        futr_exog_list=futr_exog_columns,
        hist_exog_list=hist_exog_columns,
        target_transform=config.target_transform,
        exog_scaler=config.exog_scaler,
        loss_name=config.loss_name,
        loss_delta=config.loss_delta,
        direction_loss_weight=config.direction_loss_weight,
        direction_loss_scale=config.direction_loss_scale,
        quantiles=list(config.quantiles),
        quantile_weights=list(config.quantile_weights),
        quantile_deltas=list(config.quantile_deltas),
        monotonicity_penalty=config.monotonicity_penalty,
        early_stop_patience_steps=config.early_stop_patience_steps,
        val_check_steps=config.val_check_steps,
        validation_size=config.validation_size,
        windows_batch_size=config.windows_batch_size,
        ensemble_aggregation=config.ensemble_aggregation,
        ensemble_members=list(config.ensemble_members),
        random_seed=config.random_seed,
        name="nbeatsx",
    )


def build_carbon_neural_model(config: CarbonNeuralConfig) -> Any:
    model_family = str(config.model_family).lower()
    if model_family == "nhits":
        return build_nhits_model(config)
    if model_family == "nbeatsx":
        return build_nbeatsx_model(config)
    raise ValueError(f"Unsupported carbon neural model_family={config.model_family!r}.")


def _model_frame_columns(model: Any) -> list[str]:
    hist_exog = list(getattr(model, "hist_exog_list", []))
    futr_exog = list(getattr(model, "futr_exog_list", []))
    return ["unique_id", "ds", "y", *hist_exog, *futr_exog]


def predict_carbon_split(
    model: Any,
    frame: pd.DataFrame,
    *,
    split: str,
    horizon: int,
    model_name: str,
    seed: int,
    max_origins: int | None = None,
) -> pd.DataFrame:
    origins = evaluation_origins(frame, split=split, horizon=horizon)
    if max_origins is not None:
        origins = origins.head(max_origins).copy()

    rows: list[dict[str, Any]] = []
    for _, origin_row in origins.iterrows():
        history_full = frame.loc[frame["ds"] <= origin_row["ds"]].copy()
        future_full = frame.loc[(frame["ds"] > origin_row["ds"]) & (frame["ds"] <= origin_row["ds"] + pd.Timedelta(days=horizon))].copy()
        if len(future_full) != horizon:
            raise ValueError(f"Expected {horizon} future rows for origin {origin_row['actual_ds']}, got {len(future_full)}.")
        history = history_full.loc[:, [column for column in _model_frame_columns(model) if column in history_full.columns]].copy()
        future = future_full.loc[:, [column for column in _model_frame_columns(model) if column in future_full.columns]].copy()
        prediction = model.predict(history_df=history, future_df=future)
        prediction = normalize_model_prediction_output(prediction, future_df=future, model_name=model_name)
        prediction = prediction.sort_values(["ds", "quantile"], na_position="last").reset_index(drop=True)
        future_full = future_full.sort_values("ds").reset_index(drop=True)
        future_by_ds = {pd.Timestamp(row.ds): row for row in future_full.itertuples(index=False)}
        horizon_by_ds = {
            pd.Timestamp(row.ds): step
            for step, row in enumerate(future_full.itertuples(index=False), start=1)
        }
        for pred_row in prediction.itertuples(index=False):
            pred_ds = pd.Timestamp(pred_row.ds)
            future_row = future_by_ds[pred_ds]
            rows.append(
                {
                    "origin_ds": origin_row["actual_ds"],
                    "target_ds": future_row.actual_ds,
                    "ds": future_row.actual_ds,
                    "origin_y": float(origin_row.y),
                    "y": float(future_row.y),
                    "y_pred": float(pred_row.y_pred),
                    "horizon": int(horizon_by_ds[pred_ds]),
                    "model": model_name,
                    "split": split,
                    "seed": seed,
                    "quantile": pred_row.quantile,
                    "metadata": prediction_metadata(pd.Timestamp(origin_row["actual_ds"])),
                    "train_rows": int(len(history_full)),
                }
            )
    return pd.DataFrame(rows)


def metrics_by_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    overall = compute_metrics(predictions.loc[:, ["ds", "y", "y_pred"]].copy())
    rows.append({"model": predictions["model"].iloc[0], "split": predictions["split"].iloc[0], "horizon": "overall", **overall, "rows": len(predictions)})
    for horizon, horizon_df in predictions.groupby("horizon", sort=True):
        metric_payload = compute_metrics(horizon_df.loc[:, ["ds", "y", "y_pred"]].copy())
        rows.append(
            {
                "model": predictions["model"].iloc[0],
                "split": predictions["split"].iloc[0],
                "horizon": f"h{int(horizon)}",
                **metric_payload,
                "rows": len(horizon_df),
            }
        )
    return pd.DataFrame(rows)


def snapshot_training_model(
    model: Any,
    train_df: pd.DataFrame,
    *,
    output_dir: Path,
    model_name: str,
    split: str,
) -> Path:
    snapshot_dir = output_dir / "snapshots" / f"{model_name}_{split}"
    return save_model_snapshot_bundle(
        model,
        model_name=str(getattr(model, "name", model_name)).split("_", maxsplit=1)[0],
        snapshot_path=snapshot_dir,
        history_df=train_df.loc[:, ["ds", "y"]].copy(),
        prediction_horizon=model.h,
        prediction_freq=model.freq,
    )


def write_run_outputs(
    *,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    output_dir: Path,
    config: CarbonNeuralConfig,
    split: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_family = str(config.model_family).lower()
    predictions_path = output_dir / f"{model_family}_secondary_{split}_predictions.csv"
    metrics_path = output_dir / f"{model_family}_secondary_{split}_metrics.csv"
    config_path = output_dir / "run_config.json"
    predictions.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    config_path.write_text(json.dumps(config.__dict__, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"predictions": predictions_path, "metrics": metrics_path, "config": config_path}
