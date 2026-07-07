from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pjm_forecast.eu_ets_experiment_analysis import (
    build_constrained_horizon_stacking_ensemble,
    build_persistence_predictions,
    build_weighted_ensemble,
    constrained_horizon_stacking_weights,
    granger_like_first_difference_tests,
    lag_copy_diagnostics,
    load_metric_batch,
    load_prediction_batch,
    metric_rows,
    regime_diagnostics,
    stacking_weight_diagnostics,
    validation_weights,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze EU ETS carbon experiment batches.")
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--data-input",
        type=Path,
        default=Path(
            "data/processed/eu_ets/eua_secondary_neuralforecast_auction_power_fundamentals_core_exog_model_ready_2019_2026_trimmed_nonan.csv"
        ),
    )
    parser.add_argument("--max-granger-lag", type=int, default=5)
    parser.add_argument("--top-granger-columns", type=int, default=60)
    return parser.parse_args()


def _plot_outputs(metrics: pd.DataFrame, regime: pd.DataFrame, granger: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    overall = metrics[(metrics["horizon"].astype(str) == "overall") & (metrics["split"].astype(str) == "test")].copy()
    if not overall.empty:
        top = overall.sort_values("mae").head(25)
        fig, ax = plt.subplots(figsize=(10, max(4, len(top) * 0.28)))
        ax.barh(top["model"].astype(str), top["mae"], color="#4C78A8")
        ax.invert_yaxis()
        ax.set_xlabel("MAE")
        ax.set_title("EU ETS test overall MAE")
        fig.tight_layout()
        fig.savefig(plots_dir / "overall_mae_test.png", dpi=180)
        plt.close(fig)
        if "skill_mae_vs_persistence" in top.columns:
            skill_top = overall.sort_values("skill_mae_vs_persistence", ascending=False).head(25)
            fig, ax = plt.subplots(figsize=(10, max(4, len(skill_top) * 0.28)))
            ax.barh(skill_top["model"].astype(str), skill_top["skill_mae_vs_persistence"].astype(float), color="#59A14F")
            ax.axvline(0.0, color="black", linewidth=1.0)
            ax.invert_yaxis()
            ax.set_xlabel("MAE skill vs persistence")
            ax.set_title("EU ETS test overall skill")
            fig.tight_layout()
            fig.savefig(plots_dir / "overall_skill_test.png", dpi=180)
            plt.close(fig)

    horizon = metrics[(metrics["horizon"].astype(str) != "overall") & (metrics["split"].astype(str) == "test")].copy()
    if not horizon.empty:
        top_models = overall.sort_values("mae").head(8)["model"].astype(str).tolist()
        horizon = horizon[horizon["model"].astype(str).isin(top_models)].copy()
        horizon["horizon_num"] = horizon["horizon"].astype(str).str.removeprefix("h").astype(int)
        fig, ax = plt.subplots(figsize=(9, 5))
        for model, group in horizon.groupby("model"):
            ax.plot(group.sort_values("horizon_num")["horizon_num"], group.sort_values("horizon_num")["mae"], marker="o", label=str(model))
        ax.set_xlabel("Horizon")
        ax.set_ylabel("MAE")
        ax.set_title("Horizon MAE")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(plots_dir / "horizon_mae_test.png", dpi=180)
        plt.close(fig)
        if "skill_mae_vs_persistence" in horizon.columns:
            fig, ax = plt.subplots(figsize=(9, 5))
            for model, group in horizon.groupby("model"):
                ordered = group.sort_values("horizon_num")
                ax.plot(ordered["horizon_num"], ordered["skill_mae_vs_persistence"], marker="o", label=str(model))
            ax.axhline(0.0, color="black", linewidth=1.0)
            ax.set_xlabel("Horizon")
            ax.set_ylabel("MAE skill vs persistence")
            ax.set_title("Horizon skill")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(plots_dir / "horizon_skill_test.png", dpi=180)
            plt.close(fig)

    if not regime.empty:
        subset = regime[regime["split"].astype(str).eq("test")].sort_values("mae").head(30)
        fig, ax = plt.subplots(figsize=(10, max(4, len(subset) * 0.28)))
        labels = subset["model"].astype(str) + " / " + subset["regime"].astype(str)
        ax.barh(labels, subset["mae"], color="#59A14F")
        ax.invert_yaxis()
        ax.set_xlabel("MAE")
        ax.set_title("Regime MAE")
        fig.tight_layout()
        fig.savefig(plots_dir / "regime_mae_test.png", dpi=180)
        plt.close(fig)

    if not granger.empty:
        subset = granger.sort_values("q_value").head(30)
        fig, ax = plt.subplots(figsize=(10, max(4, len(subset) * 0.28)))
        labels = subset["direction"].astype(str) + " " + subset["source"].astype(str) + " lag" + subset["lag"].astype(str)
        ax.barh(labels, subset["q_value"], color="#E15759")
        ax.invert_yaxis()
        ax.set_xlabel("BH q-value")
        ax.set_title("Granger-like first-difference diagnostics")
        fig.tight_layout()
        fig.savefig(plots_dir / "granger_q_values.png", dpi=180)
        plt.close(fig)


def _plot_prediction_diagnostics(predictions: pd.DataFrame, lag_copy: pd.DataFrame, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    frame = predictions.copy()
    if "origin_y" not in frame.columns:
        frame["origin_y"] = pd.NA
    frame = frame.dropna(subset=["origin_y", "y", "y_pred"]).copy()
    if not frame.empty:
        if "split" in frame.columns:
            test_frame = frame[frame["split"].astype(str).eq("test")].copy()
            if not test_frame.empty:
                frame = test_frame
        frame["actual_move"] = frame["y"].astype(float) - frame["origin_y"].astype(float)
        frame["predicted_move"] = frame["y_pred"].astype(float) - frame["origin_y"].astype(float)
        sample = frame.sample(n=min(len(frame), 5000), random_state=7) if len(frame) > 5000 else frame
        fig, ax = plt.subplots(figsize=(6.5, 6))
        ax.scatter(sample["actual_move"], sample["predicted_move"], s=12, alpha=0.35)
        low = float(min(sample["actual_move"].min(), sample["predicted_move"].min()))
        high = float(max(sample["actual_move"].max(), sample["predicted_move"].max()))
        ax.plot([low, high], [low, high], color="black", linewidth=1.0)
        ax.axhline(0.0, color="gray", linewidth=0.8, alpha=0.7)
        ax.axvline(0.0, color="gray", linewidth=0.8, alpha=0.7)
        ax.set_xlabel("Actual move")
        ax.set_ylabel("Predicted move")
        ax.set_title("Predicted move vs actual move")
        fig.tight_layout()
        fig.savefig(plots_dir / "predicted_move_vs_actual_move.png", dpi=180)
        plt.close(fig)

    if not lag_copy.empty and "near_origin_share_abs_le_0.10" in lag_copy.columns:
        subset = lag_copy.copy()
        if "split" in subset.columns:
            test_subset = subset[subset["split"].astype(str).eq("test")].copy()
            if not test_subset.empty:
                subset = test_subset
        subset = subset.sort_values("near_origin_share_abs_le_0.10", ascending=False).head(30)
        fig, ax = plt.subplots(figsize=(10, max(4, len(subset) * 0.28)))
        ax.barh(subset["model"].astype(str), subset["near_origin_share_abs_le_0.10"].astype(float), color="#F28E2B")
        ax.invert_yaxis()
        ax.set_xlabel("Share with |prediction - origin| <= 0.10")
        ax.set_title("Lag-copy / near-origin diagnostics")
        fig.tight_layout()
        fig.savefig(plots_dir / "lag_copy_diagnostics.png", dpi=180)
        plt.close(fig)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
        else:
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else str(value))
    headers = list(display.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in display.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |")
    return "\n".join(lines)


def _write_summary(metrics: pd.DataFrame, ensemble_metrics: pd.DataFrame, granger: pd.DataFrame, output_dir: Path) -> None:
    lines = ["# EU ETS Carbon Experiment Summary", ""]
    validation_overall = metrics[
        (metrics["split"].astype(str) == "validation") & (metrics["horizon"].astype(str) == "overall")
    ].copy()
    test_overall = metrics[
        (metrics["split"].astype(str) == "test") & (metrics["horizon"].astype(str) == "overall")
    ].copy()
    base_test = test_overall[test_overall["model_family"].astype(str).ne("ensemble")] if "model_family" in test_overall.columns else test_overall
    ensemble_overall = (
        ensemble_metrics[ensemble_metrics["horizon"].astype(str).eq("overall")].copy()
        if not ensemble_metrics.empty
        else pd.DataFrame()
    )

    lines.append("## Validation Selection")
    lines.append("")
    if not validation_overall.empty:
        best_validation = validation_overall.sort_values(["mae", "rmse"]).iloc[0]
        lines.append(
            "- Best validation model: "
            f"{best_validation['model']} with MAE {float(best_validation['mae']):.6g} "
            f"and RMSE {float(best_validation['rmse']):.6g}."
        )
    else:
        lines.append("- No validation overall metrics were available.")
    lines.append("")

    lines.append("## Test Result")
    lines.append("")
    if not base_test.empty:
        best_test = base_test.sort_values(["mae", "rmse"]).iloc[0]
        lines.append(
            "- Best base test model: "
            f"{best_test['model']} with MAE {float(best_test['mae']):.6g} "
            f"and RMSE {float(best_test['rmse']):.6g}."
        )
    else:
        lines.append("- No base test overall metrics were available.")
    lines.append("")

    lines.append("## Persistence Benchmark")
    lines.append("")
    persistence = test_overall[test_overall["model"].astype(str).eq("persistence")].copy()
    non_persistence = test_overall[test_overall["model"].astype(str).ne("persistence")].copy()
    if not persistence.empty and not non_persistence.empty:
        persistence_row = persistence.sort_values(["mae", "rmse"]).iloc[0]
        best_candidate = non_persistence.sort_values(["mae", "rmse"]).iloc[0]
        aligned_persistence_mae = (
            float(best_candidate["persistence_mae"])
            if "persistence_mae" in best_candidate.index and pd.notna(best_candidate["persistence_mae"])
            else float(persistence_row["mae"])
        )
        delta = float(best_candidate["mae"]) - aligned_persistence_mae
        skill = (
            float(best_candidate["skill_mae_vs_persistence"])
            if "skill_mae_vs_persistence" in best_candidate.index and pd.notna(best_candidate["skill_mae_vs_persistence"])
            else 1.0 - float(best_candidate["mae"]) / aligned_persistence_mae
        )
        verdict = "beat persistence" if delta < 0.0 else "did not beat persistence"
        lines.append(
            f"- {best_candidate['model']} {verdict} "
            f"(model MAE {float(best_candidate['mae']):.6g}, "
            f"persistence MAE {aligned_persistence_mae:.6g}, "
            f"delta {delta:.6g}, skill {skill:.6g})."
        )
    elif persistence.empty:
        lines.append("- Persistence metrics were not available.")
    else:
        lines.append("- No non-persistence test model was available for comparison.")
    lines.append("")

    lines.append("## Ensemble Effectiveness")
    lines.append("")
    if not ensemble_overall.empty and not base_test.empty:
        best_ensemble = ensemble_overall.sort_values(["mae", "rmse"]).iloc[0]
        best_base = base_test.sort_values(["mae", "rmse"]).iloc[0]
        delta = float(best_ensemble["mae"]) - float(best_base["mae"])
        verdict = "improved over" if delta < 0 else "did not beat"
        lines.append(
            "- Best ensemble "
            f"{best_ensemble['model']} {verdict} the best base model "
            f"(ensemble MAE {float(best_ensemble['mae']):.6g}, "
            f"base MAE {float(best_base['mae']):.6g}, delta {delta:.6g})."
        )
    elif ensemble_overall.empty:
        lines.append("- Ensemble metrics were not produced.")
    else:
        lines.append("- Base test metrics were unavailable, so ensemble effectiveness was not evaluated.")
    lines.append("")

    lines.append("## Granger Support")
    lines.append("")
    if not granger.empty:
        feature_to_carbon = granger[granger["direction"].astype(str).eq("feature_to_carbon")].copy()
        carbon_to_feature = granger[granger["direction"].astype(str).eq("carbon_to_feature")].copy()
        ftc_support = not feature_to_carbon.empty and float(feature_to_carbon["q_value"].min()) < 0.05
        ctf_support = not carbon_to_feature.empty and float(carbon_to_feature["q_value"].min()) < 0.05
        lines.append(
            "- First-difference diagnostics "
            f"{'support' if ftc_support else 'do not support'} feature-to-carbon lag effects and "
            f"{'support' if ctf_support else 'do not support'} carbon-to-feature lag effects at BH q<0.05."
        )
    else:
        lines.append("- Granger-like diagnostics were not produced.")
    lines.append("")

    for split in ["validation", "test"]:
        overall = metrics[(metrics["split"].astype(str) == split) & (metrics["horizon"].astype(str) == "overall")].copy()
        if overall.empty:
            continue
        lines.append(f"## {split.title()} Top Overall MAE")
        lines.append("")
        lines.append(_markdown_table(overall.sort_values("mae").head(10)))
        lines.append("")
    if not ensemble_metrics.empty:
        lines.append("## Ensemble Results")
        lines.append("")
        lines.append(_markdown_table(ensemble_metrics[ensemble_metrics["horizon"].astype(str).eq("overall")].sort_values(["split", "mae"])))
        lines.append("")
    if not granger.empty:
        lines.append("## Granger-like Diagnostics")
        lines.append("")
        lines.append(_markdown_table(granger.sort_values("q_value").head(20)))
        lines.append("")
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or (args.artifact_root / "analysis")
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_predictions = load_prediction_batch(args.artifact_root)
    base_predictions = raw_predictions[raw_predictions["model"].astype(str).ne("persistence")].copy()
    persistence_predictions = build_persistence_predictions(base_predictions)
    predictions = pd.concat([base_predictions, persistence_predictions], ignore_index=True, sort=False)
    metrics = metric_rows(predictions)
    persistence_predictions.to_csv(output_dir / "persistence_predictions.csv", index=False)
    predictions.to_csv(output_dir / "all_predictions.csv", index=False)
    metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    metrics[(metrics["horizon"].astype(str) == "overall")].sort_values(["split", "mae"]).to_csv(
        output_dir / "overall_skill_table.csv", index=False
    )
    metrics[(metrics["horizon"].astype(str) != "overall")].sort_values(["split", "horizon", "mae"]).to_csv(
        output_dir / "horizon_skill_table.csv", index=False
    )
    if "target_mode" in metrics.columns:
        metrics.groupby(["split", "target_mode", "horizon"], dropna=False, as_index=False)[
            ["mae", "rmse", "skill_mae_vs_persistence"]
        ].mean().to_csv(output_dir / "target_mode_comparison.csv", index=False)
    if "feature_set" in metrics.columns:
        metrics.groupby(["split", "feature_set", "horizon"], dropna=False, as_index=False)[
            ["mae", "rmse", "skill_mae_vs_persistence"]
        ].mean().to_csv(output_dir / "feature_ablation_comparison.csv", index=False)

    ensemble_frames = []
    ensemble_weights = []
    ensemble_metrics = pd.DataFrame()
    try:
        global_weights = validation_weights(metrics, split="validation", by_horizon=False)
        horizon_weights = validation_weights(metrics, split="validation", by_horizon=True)
        ensemble_weights.extend([global_weights.assign(weight_type="global"), horizon_weights.assign(weight_type="horizon")])
        ensemble_frames.append(build_weighted_ensemble(predictions, global_weights, split="test", model_name="ensemble_global_validation_mae"))
        ensemble_frames.append(build_weighted_ensemble(predictions, horizon_weights, split="test", model_name="ensemble_horizon_validation_mae"))
    except ValueError as exc:
        (output_dir / "ensemble_skipped.txt").write_text(str(exc), encoding="utf-8")
    try:
        validation_models = set(predictions.loc[predictions["split"].astype(str).eq("validation"), "model"].astype(str))
        test_models = set(predictions.loc[predictions["split"].astype(str).eq("test"), "model"].astype(str))
        constrained_weights = constrained_horizon_stacking_weights(
            predictions,
            split="validation",
            candidate_models=sorted(validation_models & test_models),
        )
        constrained_weights.to_csv(output_dir / "ensemble_constrained_horizon_weights.csv", index=False)
        stacking_weight_diagnostics(constrained_weights).to_csv(output_dir / "ensemble_constrained_horizon_diagnostics.csv", index=False)
        ensemble_frames.append(
            build_constrained_horizon_stacking_ensemble(
                predictions,
                constrained_weights,
                split="test",
                model_name="ensemble_constrained_horizon_mae",
                min_models=int(constrained_weights["model"].nunique()),
            )
        )
    except (ImportError, ValueError) as exc:
        (output_dir / "constrained_stacking_skipped.txt").write_text(str(exc), encoding="utf-8")

    if ensemble_frames:
        ensembles = pd.concat(ensemble_frames, ignore_index=True)
        ensembles.to_csv(output_dir / "ensemble_predictions.csv", index=False)
        ensemble_metrics = metric_rows(ensembles)
        ensemble_metrics.to_csv(output_dir / "ensemble_metrics.csv", index=False)
        pd.concat(ensemble_weights, ignore_index=True).to_csv(output_dir / "ensemble_weights.csv", index=False)
        metrics = pd.concat([metrics, ensemble_metrics], ignore_index=True, sort=False)
        metrics.to_csv(output_dir / "all_metrics_with_ensembles.csv", index=False)

    prediction_with_ensembles = pd.concat([predictions, *ensemble_frames], ignore_index=True, sort=False) if ensemble_frames else predictions
    regime = regime_diagnostics(prediction_with_ensembles)
    regime.to_csv(output_dir / "regime_diagnostics.csv", index=False)
    regime.to_csv(output_dir / "regime_skill_table.csv", index=False)
    lag_copy = lag_copy_diagnostics(prediction_with_ensembles)
    lag_copy.to_csv(output_dir / "lag_copy_diagnostics.csv", index=False)

    granger = pd.DataFrame()
    if args.data_input.exists():
        data = pd.read_csv(args.data_input, parse_dates=["ds"])
        candidate_columns = [
            column
            for column in data.columns
            if column not in {"unique_id", "ds", "split", "y"} and pd.api.types.is_numeric_dtype(data[column])
        ][: args.top_granger_columns]
        granger = granger_like_first_difference_tests(data, max_lag=args.max_granger_lag, candidate_columns=candidate_columns)
        granger.to_csv(output_dir / "granger_diagnostics.csv", index=False)

    _plot_outputs(metrics, regime, granger, output_dir)
    _plot_prediction_diagnostics(prediction_with_ensembles, lag_copy, output_dir)
    _write_summary(metrics, ensemble_metrics, granger, output_dir)
    print(f"analysis written: {output_dir}")


if __name__ == "__main__":
    main()
