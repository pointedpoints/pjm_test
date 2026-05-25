import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (SCRIPT_DIR, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_score_gated_quantile_morphing as morph
import run_score_gated_quantile_morphing_triage as triage


DEFAULT_PHASE1_DIR = Path("/mnt/c/Users/LiamZhang/Desktop/PJM_Experiments/score_gated_quantile_morphing_20260513")
DEFAULT_OUTPUT_DIR = DEFAULT_PHASE1_DIR / "hard_switch_tail_calibration"
TAIL_QUANTILES = (0.90, 0.95, 0.99)
REQUIRED_QUANTILES = (0.50, 0.90, 0.95, 0.99)
RESIDUAL_QUANTILE_GRID = (0.50, 0.70, 0.85, 0.90, 0.95, 0.98, 0.99)
RISK_COLUMNS = morph.RISK_COLUMNS


@dataclass(frozen=True)
class TailCalibrationParams:
    base_method: str
    calibrated_method: str
    gate_multiplier: str
    residual_quantile: float
    offsets: dict[str, float]


def require_tail_quantiles(frame: pd.DataFrame) -> list[float]:
    present = sorted(float(value) for value in frame["quantile"].dropna().unique())
    for quantile in REQUIRED_QUANTILES:
        if not any(math.isclose(value, quantile, rel_tol=0.0, abs_tol=1e-9) for value in present):
            raise ValueError(f"Required quantile {quantile} is missing")
    return [float(value) for value in REQUIRED_QUANTILES]


def finite_optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def quantile_key(quantile: float) -> str:
    return f"{float(quantile):g}"


def fit_tail_offsets(frame: pd.DataFrame, *, residual_quantile: float) -> dict[str, float]:
    require_tail_quantiles(frame)
    offsets: dict[str, float] = {}
    for quantile in TAIL_QUANTILES:
        sub = frame.loc[np.isclose(frame["quantile"].astype(float), quantile)].copy()
        residual = (sub["y"].astype(float) - sub["y_pred"].astype(float)).clip(lower=0.0)
        offsets[quantile_key(quantile)] = float(residual.quantile(float(residual_quantile)))
    return offsets


def gate_multiplier_series(frame: pd.DataFrame, gate_multiplier: str, selected_params: dict[str, Any] | None = None) -> pd.Series:
    context = triage.add_risk_columns(frame, selected_params)
    values = pd.Series(1.0, index=context["ds"])
    if gate_multiplier == "global":
        return values
    # ── binary hard-switch multipliers (0/1 based on risk >= threshold) ──
    if gate_multiplier in ("hard", "hard_daily"):
        # legacy "hard" is an alias for hard_daily (daily-only mask)
        gates = np.nan_to_num(context["selected_daily_gate"].to_numpy(dtype=float), nan=0.0)
        return pd.Series(np.where(gates >= 0.5, 1.0, 0.0), index=context["ds"])
    if gate_multiplier == "hard_hourly":
        gates = np.nan_to_num(context["selected_hourly_gate"].to_numpy(dtype=float), nan=0.0)
        return pd.Series(np.where(gates >= 0.5, 1.0, 0.0), index=context["ds"])
    if gate_multiplier == "hard_max_daily_hourly":
        daily = np.nan_to_num(context["selected_daily_gate"].to_numpy(dtype=float), nan=0.0)
        hourly = np.nan_to_num(context["selected_hourly_gate"].to_numpy(dtype=float), nan=0.0)
        combined = np.maximum(
            np.where(daily >= 0.5, 1.0, 0.0),
            np.where(hourly >= 0.5, 1.0, 0.0),
        )
        return pd.Series(combined, index=context["ds"])
    # ── continuous sigmoid multipliers ──
    if gate_multiplier == "daily":
        return pd.Series(context["selected_daily_gate"].fillna(1.0).to_numpy(dtype=float), index=context["ds"])
    if gate_multiplier == "hourly":
        return pd.Series(context["selected_hourly_gate"].fillna(1.0).to_numpy(dtype=float), index=context["ds"])
    if gate_multiplier == "max_daily_hourly":
        daily = context["selected_daily_gate"].fillna(0.0).to_numpy(dtype=float)
        hourly = context["selected_hourly_gate"].fillna(0.0).to_numpy(dtype=float)
        return pd.Series(np.maximum(daily, hourly), index=context["ds"])
    raise ValueError(f"Unsupported gate_multiplier: {gate_multiplier}")


def apply_tail_calibration(
    frame: pd.DataFrame,
    params: TailCalibrationParams,
    *,
    split_name: str,
    selected_params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    require_tail_quantiles(frame)
    output = frame.copy()
    output["ds"] = pd.to_datetime(output["ds"])
    multipliers = gate_multiplier_series(output, params.gate_multiplier, selected_params)
    for quantile in TAIL_QUANTILES:
        key = quantile_key(quantile)
        mask = np.isclose(output["quantile"].astype(float), quantile)
        additions = output.loc[mask, "ds"].map(multipliers).astype(float) * float(params.offsets.get(key, 0.0))
        output.loc[mask, "y_pred"] = output.loc[mask, "y_pred"].astype(float).to_numpy() + additions.to_numpy()
    output["model"] = params.calibrated_method
    repaired, repair = morph.repair_monotonic_quantiles(output, method_name=params.calibrated_method, split_name=split_name)
    repair["base_method"] = params.base_method
    repair["gate_multiplier"] = params.gate_multiplier
    repair["residual_quantile"] = params.residual_quantile
    return repaired, repair


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline hard-switch tail calibration experiment.")
    parser.add_argument("--phase1-dir", default=str(DEFAULT_PHASE1_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--residual-quantile-grid", type=float, nargs="+", default=None,
                        help="Override residual quantile grid (e.g. 0.5 0.7 0.85 0.9 0.95 0.98 0.99)")
    parser.add_argument("--day-threshold-value", type=float, default=None,
                        help="Override selected_params day_threshold_value")
    parser.add_argument("--hour-threshold-value", type=float, default=None,
                        help="Override selected_params hour_threshold_value")
    parser.add_argument("--k", type=float, default=None,
                        help="Override selected_params k")
    args = parser.parse_args()
    run(
        Path(args.phase1_dir), Path(args.output_dir),
        residual_quantile_grid=tuple(args.residual_quantile_grid) if args.residual_quantile_grid else None,
        day_threshold_value=args.day_threshold_value,
        hour_threshold_value=args.hour_threshold_value,
        k_override=args.k,
    )


def selected_params_from_dict(payload: dict[str, Any]) -> morph.CandidateParams:
    return morph.CandidateParams(
        method=str(payload["method"]),
        gate_type=str(payload["gate_type"]),
        day_threshold_quantile=finite_optional_float(payload.get("day_threshold_quantile")),
        day_threshold_value=finite_optional_float(payload.get("day_threshold_value")),
        hour_threshold_quantile=finite_optional_float(payload.get("hour_threshold_quantile")),
        hour_threshold_value=finite_optional_float(payload.get("hour_threshold_value")),
        k=float(payload.get("k", 2.0)),
        q_scale_template=str(payload.get("q_scale_template", "uniform")),
        hard_switch=bool(payload.get("hard_switch", False)),
    )


def hard_switch_candidate_params(selected_params: dict[str, Any]) -> list[morph.CandidateParams]:
    day_threshold_quantile = finite_optional_float(selected_params.get("day_threshold_quantile"))
    day_threshold_value = finite_optional_float(selected_params.get("day_threshold_value"))
    hour_threshold_quantile = finite_optional_float(selected_params.get("hour_threshold_quantile"))
    hour_threshold_value = finite_optional_float(selected_params.get("hour_threshold_value"))
    k = float(selected_params.get("k", 2.0))
    return [
        morph.CandidateParams(
            method="hard_switch_daily",
            gate_type="daily",
            day_threshold_quantile=day_threshold_quantile,
            day_threshold_value=day_threshold_value,
            k=k,
            q_scale_template="uniform",
            hard_switch=True,
        ),
        morph.CandidateParams(
            method="hard_switch_hourly",
            gate_type="hourly",
            hour_threshold_quantile=hour_threshold_quantile,
            hour_threshold_value=hour_threshold_value,
            k=k,
            q_scale_template="uniform",
            hard_switch=True,
        ),
        morph.CandidateParams(
            method="hard_switch_max_daily_hourly",
            gate_type="max_daily_hourly",
            day_threshold_quantile=day_threshold_quantile,
            day_threshold_value=day_threshold_value,
            hour_threshold_quantile=hour_threshold_quantile,
            hour_threshold_value=hour_threshold_value,
            k=k,
            q_scale_template="uniform",
            hard_switch=True,
        ),
    ]


def build_base_frames(
    winsor: pd.DataFrame,
    raw: pd.DataFrame,
    selected_params_payload: dict[str, Any],
    *,
    split_name: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    frames: dict[str, pd.DataFrame] = {
        "raw_only": raw.assign(model="raw_only"),
    }
    repairs: dict[str, dict[str, Any]] = {}
    selected_params = selected_params_from_dict(selected_params_payload)
    selected, selected_repair = morph.apply_candidate(winsor, raw, selected_params, split_name=split_name)
    frames["selected_morph"] = selected
    repairs["selected_morph"] = selected_repair
    for params in hard_switch_candidate_params(selected_params_payload):
        frame, repair = morph.apply_candidate(winsor, raw, params, split_name=split_name)
        frames[params.method] = frame
        repairs[params.method] = repair
    return frames, repairs


def generate_calibration_candidates(
    frames: dict[str, pd.DataFrame],
    *,
    residual_quantile_grid: Iterable[float] = RESIDUAL_QUANTILE_GRID,
) -> list[TailCalibrationParams]:
    candidates: list[TailCalibrationParams] = []
    method_gate_options = {
        "raw_only": ("global", "daily", "hourly", "max_daily_hourly"),
        "hard_switch_daily": ("hard_daily", "hard_max_daily_hourly"),
        "hard_switch_hourly": ("hard_hourly", "hard_max_daily_hourly"),
        "hard_switch_max_daily_hourly": ("hard_max_daily_hourly", "hard_daily", "hard_hourly"),
    }
    # gate variant that is "natural" for each base_method — its name is stripped
    # from the calibrated_method label (it's the default for that base).
    self_gate_for_base: dict[str, str] = {
        "hard_switch_daily": "hard_daily",
        "hard_switch_hourly": "hard_hourly",
        "hard_switch_max_daily_hourly": "hard_max_daily_hourly",
    }
    for base_method, gate_options in method_gate_options.items():
        if base_method not in frames:
            continue
        for residual_quantile in residual_quantile_grid:
            offsets = fit_tail_offsets(frames[base_method], residual_quantile=float(residual_quantile))
            for gate in gate_options:
                calibrated_method = f"{base_method}_tail_calibrated"
                if gate != "global" and gate != self_gate_for_base.get(base_method):
                    calibrated_method = f"{base_method}_{gate}_tail_calibrated"
                candidates.append(
                    TailCalibrationParams(
                        base_method=base_method,
                        calibrated_method=calibrated_method,
                        gate_multiplier=gate,
                        residual_quantile=float(residual_quantile),
                        offsets=offsets,
                    )
                )
    return candidates


def compute_tail_metrics(frame: pd.DataFrame) -> dict[str, float]:
    base = triage.metric_row(frame, triage.normalize_context(frame), triage.build_frozen_thresholds(triage.normalize_context(frame)), "daily_max_q95")
    # Compute daily max q99 gap separately since triage.metric_row may not have it
    try:
        grid = frame.pivot(index="ds", columns="quantile", values="y_pred").sort_index(axis=1)
        q99_col = next((float(c) for c in grid.columns if np.isclose(float(c), 0.99)), None)
        if q99_col is not None and "y" in frame.columns:
            y_series = frame.groupby("ds", sort=True)["y"].first().reindex(grid.index).astype(float)
            daily = pd.DataFrame({"y": y_series, "q99": grid[q99_col].astype(float)})
            daily["day"] = pd.DatetimeIndex(daily.index).floor("D")
            maxima = daily.groupby("day", sort=True)[["y", "q99"]].max()
            under = (maxima["y"] - maxima["q99"]).clip(lower=0.0)
            dm_q50_mae = float(np.abs(maxima["y"] - maxima["q99"]).mean())
            dm_q99_gap = float(under.mean())
        else:
            dm_q50_mae = float("nan")
            dm_q99_gap = float("nan")
    except Exception:
        dm_q50_mae = float("nan")
        dm_q99_gap = float("nan")

    return {
        "q50_mae": base["q50_mae"],
        "pinball_all": base["pinball_all"],
        "pinball_q90_q95_q99": base["pinball_q90_q95_q99"],
        "q99_underprediction_mean": base["q99_underprediction_mean"],
        "q99_underprediction_max": base["q99_underprediction_max"],
        "coverage_80": base["coverage_80"],
        "coverage_90": base["coverage_90"],
        "coverage_98": base["coverage_98"],
        "interval_width_98_mean": base["interval_width_98_mean"],
        "normal_day_pinball": base["normal_day_pinball"],
        "normal_day_q50_mae": base["normal_day_q50_mae"],
        "normal_day_width_98_mean": base["normal_day_width_98_mean"],
        "spike_day_q50_mae": base["spike_day_q50_mae"],
        "daily_max_q50_mae": dm_q50_mae,
        "daily_max_q99_gap_mean": dm_q99_gap,
    }


def selection_objective(metrics: dict[str, float], selected_morph_metrics: dict[str, float]) -> dict[str, float]:
    coverage = float(metrics.get("coverage_98", float("nan")))
    coverage_penalty = 10.0 * max(0.0, 0.94 - coverage) + 4.0 * max(0.0, coverage - 0.995)
    normal_pinball_guard_penalty = 5.0 * max(
        0.0,
        float(metrics.get("normal_day_pinball", float("nan"))) - float(selected_morph_metrics["normal_day_pinball"]) * 1.03,
    )
    normal_width_guard_penalty = 0.5 * max(
        0.0,
        float(metrics.get("normal_day_width_98_mean", float("nan"))) - float(selected_morph_metrics["normal_day_width_98_mean"]) * 1.10,
    )
    objective = (
        float(metrics["pinball_q90_q95_q99"])
        + 0.20 * float(metrics["q99_underprediction_mean"])
        + 0.05 * float(metrics["q99_underprediction_max"])
        + coverage_penalty
        + normal_pinball_guard_penalty
        + normal_width_guard_penalty
    )
    return {
        "objective": float(objective),
        "coverage_penalty": float(coverage_penalty),
        "normal_pinball_guard_penalty": float(normal_pinball_guard_penalty),
        "normal_width_guard_penalty": float(normal_width_guard_penalty),
    }


def metrics_rows(frames: dict[str, pd.DataFrame], *, split_name: str) -> pd.DataFrame:
    rows = []
    for method, frame in frames.items():
        rows.append({"split": split_name, "method": method, **compute_tail_metrics(frame)})
    return pd.DataFrame(rows)


def load_phase1_payload(phase1_dir: Path) -> tuple[dict[str, Any], dict[str, str]]:
    path = phase1_dir / "best_params.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase1 best_params.json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected_params = payload.get("selected_params")
    input_files = payload.get("input_files")
    if not isinstance(selected_params, dict):
        raise ValueError("best_params.json missing selected_params")
    if not isinstance(input_files, dict):
        raise ValueError("best_params.json missing input_files")
    return selected_params, {str(key): str(value) for key, value in input_files.items()}


def load_raw_context_predictions(input_files: dict[str, str]) -> dict[str, dict[str, pd.DataFrame]]:
    feature = morph.read_feature_store(Path(input_files["feature_store"]))
    result: dict[str, dict[str, pd.DataFrame]] = {}
    for split in ("validation", "test"):
        winsor = morph.replace_with_raw_context(
            morph.read_prediction(Path(input_files[f"winsor_{split}"]), f"winsor {split}"),
            feature,
            label=f"winsor {split}",
        )
        raw = morph.replace_with_raw_context(
            morph.read_prediction(Path(input_files[f"raw_{split}"]), f"raw {split}"),
            feature,
            label=f"raw {split}",
        )
        morph.validate_aligned_predictions(winsor, raw, label=split)
        result[split] = {"winsor": winsor, "raw": raw}
    return result


def strict_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return strict_json_value(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return str(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(strict_json_value(payload), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def write_report(
    path: Path,
    *,
    best: TailCalibrationParams,
    validation_grid: pd.DataFrame,
    test_metrics: pd.DataFrame,
) -> None:
    best_row = validation_grid.iloc[0].to_dict()
    lines = [
        "# Hard Switch Tail Calibration Report",
        "",
        "## Executive Summary",
        "",
        f"- Selected Phase2 candidate: `{best.calibrated_method}`.",
        f"- Base method: `{best.base_method}`.",
        f"- Gate multiplier: `{best.gate_multiplier}`.",
        f"- Residual quantile: `{best.residual_quantile}`.",
        f"- Validation objective: {float(best_row['objective']):.4f}.",
        "",
        "## Test Metrics",
        "",
        frame_to_markdown(test_metrics),
        "",
        "## Guardrails",
        "",
        "- q50 is preserved by tail calibration.",
        "- q90/q95/q99 receive non-negative additive offsets only.",
        "- validation_calib fits offsets, validation_select selects candidates, test is apply-only.",
        "- No training, retrieval, CQR, bidding proxy, or main pipeline integration is performed.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def frame_to_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append([markdown_cell(value) for value in row])
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def markdown_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|")


def run(phase1_dir: Path, output_dir: Path, *, residual_quantile_grid: tuple[float, ...] | None = None,
        day_threshold_value: float | None = None, hour_threshold_value: float | None = None,
        k_override: float | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_params, input_files = load_phase1_payload(phase1_dir)
    # Apply optional overrides
    if day_threshold_value is not None:
        selected_params["day_threshold_value"] = day_threshold_value
    if hour_threshold_value is not None:
        selected_params["hour_threshold_value"] = hour_threshold_value
    if k_override is not None:
        selected_params["k"] = k_override
    split_inputs = load_raw_context_predictions(input_files)

    winsor_calib, winsor_select = morph.split_validation_calib_select(split_inputs["validation"]["winsor"])
    raw_calib, raw_select = morph.split_validation_calib_select(split_inputs["validation"]["raw"])

    calib_frames, calib_repairs = build_base_frames(winsor_calib, raw_calib, selected_params, split_name="validation_calib")
    select_frames, select_repairs = build_base_frames(winsor_select, raw_select, selected_params, split_name="validation_select")
    test_frames, test_repairs = build_base_frames(
        split_inputs["test"]["winsor"],
        split_inputs["test"]["raw"],
        selected_params,
        split_name="test",
    )

    best, validation_grid, select_calibrated, select_calibration_repairs = select_best_calibration(
        calib_frames,
        select_frames,
        split_name="validation_select",
        selected_params=selected_params,
        residual_quantile_grid=residual_quantile_grid or RESIDUAL_QUANTILE_GRID,
    )

    test_best, test_best_repair = apply_tail_calibration(test_frames[best.base_method], best, split_name="test", selected_params=selected_params)

    raw_best = next(candidate for candidate in generate_calibration_candidates(calib_frames,
        residual_quantile_grid=residual_quantile_grid or RESIDUAL_QUANTILE_GRID) if candidate.base_method == "raw_only")
    raw_select_calibrated, raw_select_repair = apply_tail_calibration(select_frames["raw_only"], raw_best, split_name="validation_select", selected_params=selected_params)
    raw_test_calibrated, raw_test_repair = apply_tail_calibration(test_frames["raw_only"], raw_best, split_name="test", selected_params=selected_params)

    output_frames = {
        **test_frames,
        best.calibrated_method: test_best,
        raw_best.calibrated_method: raw_test_calibrated,
    }
    test_metrics = metrics_rows(output_frames, split_name="test")
    scorecard = pd.concat(
        [
            metrics_rows({**select_frames, best.calibrated_method: select_calibrated[best.calibrated_method], raw_best.calibrated_method: raw_select_calibrated}, split_name="validation_select"),
            test_metrics,
        ],
        ignore_index=True,
    )

    repair_rows = list(calib_repairs.values()) + list(select_repairs.values()) + list(test_repairs.values())
    repair_rows.extend(select_calibration_repairs.values())
    repair_rows.extend([test_best_repair, raw_select_repair, raw_test_repair])

    validation_grid.to_csv(output_dir / "calibration_candidates_validation_select.csv", index=False)
    test_metrics.to_csv(output_dir / "test_metrics.csv", index=False)
    scorecard.to_csv(output_dir / "scorecard.csv", index=False)
    pd.DataFrame(repair_rows).to_csv(output_dir / "repair_stats.csv", index=False)
    write_json(output_dir / "tail_calibration_params.json", {"selected": asdict(best), "raw_reference": asdict(raw_best), "input_files": input_files})

    select_calibrated[best.calibrated_method].to_parquet(output_dir / "hard_switch_tail_calibrated_validation_select.parquet", index=False)
    test_best.to_parquet(output_dir / "hard_switch_tail_calibrated_test.parquet", index=False)
    raw_select_calibrated.to_parquet(output_dir / "raw_tail_calibrated_validation_select.parquet", index=False)
    raw_test_calibrated.to_parquet(output_dir / "raw_tail_calibrated_test.parquet", index=False)
    write_report(output_dir / "REPORT.md", best=best, validation_grid=validation_grid, test_metrics=test_metrics)


def select_best_calibration(
    calib_frames: dict[str, pd.DataFrame],
    select_frames: dict[str, pd.DataFrame],
    *,
    selected_params: dict[str, Any] | None = None,
    residual_quantile_grid: Iterable[float] = RESIDUAL_QUANTILE_GRID,
    split_name: str,
) -> tuple[TailCalibrationParams, pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    selected_morph_metrics = compute_tail_metrics(select_frames["selected_morph"])
    candidates = generate_calibration_candidates(calib_frames, residual_quantile_grid=residual_quantile_grid)
    calibrated_frames: dict[str, pd.DataFrame] = {}
    repairs: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    best: TailCalibrationParams | None = None
    best_objective = float("inf")
    for params in candidates:
        frame, repair = apply_tail_calibration(select_frames[params.base_method], params, split_name=split_name, selected_params=selected_params)
        metrics = compute_tail_metrics(frame)
        objective = selection_objective(metrics, selected_morph_metrics)
        row = {
            "split": split_name,
            **asdict(params),
            **metrics,
            **objective,
            **{f"repair_{key}": value for key, value in repair.items() if key not in {"method", "split"}},
        }
        rows.append(row)
        calibrated_frames[params.calibrated_method] = frame
        repairs[params.calibrated_method] = repair
        if objective["objective"] < best_objective:
            best_objective = objective["objective"]
            best = params
    if best is None:
        raise RuntimeError("No tail calibration candidate was generated.")
    grid = pd.DataFrame(rows).sort_values(["objective", "calibrated_method"]).reset_index(drop=True)
    return best, grid, calibrated_frames, repairs


if __name__ == "__main__":
    main()
