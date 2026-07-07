from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from pjm_forecast.eu_ets_experiment_analysis import (
    apply_h1_move_gate,
    build_persistence_predictions,
    fit_h1_move_gate,
    load_prediction_batch,
    metric_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze h1 EUA forecasts against last-known-price persistence.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--thresholds", type=float, nargs="*", default=None)
    return parser.parse_args()


def run_analysis(input_dir: Path, output_dir: Path, *, thresholds: Sequence[float] | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_predictions = load_prediction_batch(input_dir)
    h1_predictions = base_predictions.loc[base_predictions["horizon"].astype(int).eq(1)].copy()
    if h1_predictions.empty:
        raise ValueError(f"No h1 predictions found under {input_dir}.")
    h1_predictions = _ensure_forecast_grid(h1_predictions)

    persistence = build_persistence_predictions(h1_predictions)
    gate = fit_h1_move_gate(h1_predictions, thresholds=thresholds)
    gated_test = apply_h1_move_gate(h1_predictions, gate, split="test")
    predictions = pd.concat([h1_predictions, persistence, gated_test], ignore_index=True, sort=False)
    metrics = metric_rows(predictions)

    h1_predictions.to_csv(output_dir / "h1_base_predictions.csv", index=False)
    persistence.to_csv(output_dir / "h1_persistence_predictions.csv", index=False)
    gate.to_csv(output_dir / "h1_gate_diagnostics.csv", index=False)
    gated_test.to_csv(output_dir / "h1_gated_predictions.csv", index=False)
    metrics.sort_values(["split", "horizon", "mae", "model"]).to_csv(output_dir / "h1_metrics.csv", index=False)
    _write_summary(metrics, gate, output_dir)


def _ensure_forecast_grid(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    if "ds" not in frame.columns and "target_ds" not in frame.columns:
        frame["ds"] = range(len(frame))
    if "target_ds" not in frame.columns:
        frame["target_ds"] = frame["ds"]
    if "ds" not in frame.columns:
        frame["ds"] = frame["target_ds"]
    if "origin_ds" not in frame.columns:
        frame["origin_ds"] = pd.NaT
    return frame


def _write_summary(metrics: pd.DataFrame, gate: pd.DataFrame, output_dir: Path) -> None:
    lines = ["# EU ETS H1 Persistence Skill Summary", ""]
    h1 = metrics.loc[metrics["horizon"].astype(str).eq("h1")].copy()
    test_h1 = h1.loc[h1["split"].astype(str).eq("test")].copy()
    validation_h1 = h1.loc[h1["split"].astype(str).eq("validation")].copy()

    lines.append("## Validation H1 Selection")
    if validation_h1.empty:
        lines.append("- No validation h1 metrics were available.")
    else:
        best_validation = validation_h1.sort_values(["mae", "rmse"]).iloc[0]
        lines.append(
            f"- Best validation h1: {best_validation['model']} "
            f"MAE {float(best_validation['mae']):.6g}, "
            f"skill {float(best_validation.get('skill_mae_vs_persistence', float('nan'))):.6g}."
        )
    lines.append("")

    lines.append("## Best Test H1")
    if test_h1.empty:
        lines.append("- No test h1 metrics were available.")
    else:
        best_test = test_h1.sort_values(["mae", "rmse"]).iloc[0]
        lines.append(
            f"- Best test h1: {best_test['model']} "
            f"MAE {float(best_test['mae']):.6g}, "
            f"RMSE {float(best_test['rmse']):.6g}, "
            f"skill {float(best_test.get('skill_mae_vs_persistence', float('nan'))):.6g}."
        )
    lines.append("")

    lines.append("## Persistence Benchmark")
    persistence = test_h1.loc[test_h1["model"].astype(str).eq("persistence")]
    non_persistence = test_h1.loc[test_h1["model"].astype(str).ne("persistence")]
    if persistence.empty or non_persistence.empty:
        lines.append("- Persistence comparison was unavailable.")
    else:
        persistence_mae = float(persistence.sort_values("mae").iloc[0]["mae"])
        best_non_persistence = non_persistence.sort_values(["mae", "rmse"]).iloc[0]
        verdict = "beat" if float(best_non_persistence["mae"]) < persistence_mae else "did not beat"
        lines.append(
            f"- Best non-persistence model {best_non_persistence['model']} {verdict} persistence "
            f"(model MAE {float(best_non_persistence['mae']):.6g}, persistence MAE {persistence_mae:.6g})."
        )
    lines.append("")

    lines.append("## H1 Move Gate")
    if gate.empty:
        lines.append("- No move-gate diagnostics were produced.")
    else:
        top_gate = gate.sort_values(["validation_mae", "model"]).iloc[0]
        lines.append(
            f"- Best validation gate: {top_gate['model']} threshold {float(top_gate['threshold']):.6g}, "
            f"validation MAE {float(top_gate['validation_mae']):.6g}, "
            f"gated share {float(top_gate['gated_share']):.3f}."
        )

    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_analysis(args.input_dir, args.output_dir, thresholds=args.thresholds)


if __name__ == "__main__":
    main()
