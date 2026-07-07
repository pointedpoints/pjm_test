from __future__ import annotations

import numpy as np
import pandas as pd


def test_validation_weights_and_weighted_ensemble_align_on_forecast_grid() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import build_weighted_ensemble, validation_weights

    metrics = pd.DataFrame(
        [
            {"split": "validation", "model": "nhits_a", "horizon": "overall", "mae": 1.0},
            {"split": "validation", "model": "xgboost_b", "horizon": "overall", "mae": 3.0},
        ]
    )
    predictions = pd.DataFrame(
        [
            {"split": "test", "model": "nhits_a", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "y": 10.0, "y_pred": 9.0},
            {"split": "test", "model": "xgboost_b", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "y": 10.0, "y_pred": 13.0},
        ]
    )

    weights = validation_weights(metrics, split="validation")
    ensemble = build_weighted_ensemble(predictions, weights, split="test", model_name="ensemble_global")

    assert weights.set_index("model")["weight"].to_dict() == {"nhits_a": 0.75, "xgboost_b": 0.25}
    assert ensemble["model"].tolist() == ["ensemble_global"]
    assert ensemble["y_pred"].tolist() == [10.0]


def test_weighted_ensemble_skips_grids_with_only_one_available_model() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import build_weighted_ensemble

    weights = pd.DataFrame(
        [
            {"model": "nhits_a", "weight": 0.5},
            {"model": "tree_b", "weight": 0.5},
        ]
    )
    predictions = pd.DataFrame(
        [
            {"split": "test", "model": "nhits_a", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "y": 10.0, "y_pred": 9.0},
            {"split": "test", "model": "tree_b", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "y": 10.0, "y_pred": 13.0},
            {"split": "test", "model": "nhits_a", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "y": 11.0, "y_pred": 12.0},
        ]
    )

    ensemble = build_weighted_ensemble(predictions, weights, split="test", model_name="ensemble_global")

    assert len(ensemble) == 1
    assert ensemble["target_ds"].tolist() == [pd.Timestamp("2024-01-02")]


def test_weighted_ensemble_requires_two_model_families_when_family_column_exists() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import build_weighted_ensemble

    weights = pd.DataFrame(
        [
            {"model": "nhits_seed7", "weight": 0.5},
            {"model": "nhits_seed11", "weight": 0.5},
            {"model": "tree_b", "weight": 0.5},
        ]
    )
    predictions = pd.DataFrame(
        [
            {"split": "test", "model": "nhits_seed7", "model_family": "nhits", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "y": 10.0, "y_pred": 9.0},
            {"split": "test", "model": "nhits_seed11", "model_family": "nhits", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "y": 10.0, "y_pred": 11.0},
            {"split": "test", "model": "nhits_seed7", "model_family": "nhits", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "y": 11.0, "y_pred": 12.0},
            {"split": "test", "model": "nhits_seed11", "model_family": "nhits", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "y": 11.0, "y_pred": 13.0},
            {"split": "test", "model": "tree_b", "model_family": "lightgbm", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "y": 11.0, "y_pred": 10.0},
        ]
    )

    ensemble = build_weighted_ensemble(predictions, weights, split="test", model_name="ensemble_global")

    assert len(ensemble) == 1
    assert ensemble["target_ds"].tolist() == [pd.Timestamp("2024-01-03")]


def test_constrained_horizon_stacking_learns_horizon_specific_simplex_weights() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import (
        build_constrained_horizon_stacking_ensemble,
        constrained_horizon_stacking_weights,
        stacking_weight_diagnostics,
    )

    predictions = pd.DataFrame(
        [
            {"split": "validation", "model": "model_a", "model_family": "a", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "origin_y": 9.0, "y": 10.0, "y_pred": 10.0},
            {"split": "validation", "model": "model_b", "model_family": "b", "origin_ds": "2024-01-01", "target_ds": "2024-01-02", "ds": "2024-01-02", "horizon": 1, "origin_y": 9.0, "y": 10.0, "y_pred": 14.0},
            {"split": "validation", "model": "model_a", "model_family": "a", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "origin_y": 10.0, "y": 12.0, "y_pred": 12.0},
            {"split": "validation", "model": "model_b", "model_family": "b", "origin_ds": "2024-01-02", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 1, "origin_y": 10.0, "y": 12.0, "y_pred": 16.0},
            {"split": "validation", "model": "model_a", "model_family": "a", "origin_ds": "2024-01-01", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 2, "origin_y": 9.0, "y": 11.0, "y_pred": 15.0},
            {"split": "validation", "model": "model_b", "model_family": "b", "origin_ds": "2024-01-01", "target_ds": "2024-01-03", "ds": "2024-01-03", "horizon": 2, "origin_y": 9.0, "y": 11.0, "y_pred": 11.0},
            {"split": "validation", "model": "model_a", "model_family": "a", "origin_ds": "2024-01-02", "target_ds": "2024-01-04", "ds": "2024-01-04", "horizon": 2, "origin_y": 10.0, "y": 13.0, "y_pred": 17.0},
            {"split": "validation", "model": "model_b", "model_family": "b", "origin_ds": "2024-01-02", "target_ds": "2024-01-04", "ds": "2024-01-04", "horizon": 2, "origin_y": 10.0, "y": 13.0, "y_pred": 13.0},
            {"split": "test", "model": "model_a", "model_family": "a", "origin_ds": "2024-01-03", "target_ds": "2024-01-04", "ds": "2024-01-04", "horizon": 1, "origin_y": 12.0, "y": 14.0, "y_pred": 14.0},
            {"split": "test", "model": "model_b", "model_family": "b", "origin_ds": "2024-01-03", "target_ds": "2024-01-04", "ds": "2024-01-04", "horizon": 1, "origin_y": 12.0, "y": 14.0, "y_pred": 18.0},
            {"split": "test", "model": "model_a", "model_family": "a", "origin_ds": "2024-01-03", "target_ds": "2024-01-05", "ds": "2024-01-05", "horizon": 2, "origin_y": 12.0, "y": 15.0, "y_pred": 19.0},
            {"split": "test", "model": "model_b", "model_family": "b", "origin_ds": "2024-01-03", "target_ds": "2024-01-05", "ds": "2024-01-05", "horizon": 2, "origin_y": 12.0, "y": 15.0, "y_pred": 15.0},
        ]
    )

    weights = constrained_horizon_stacking_weights(predictions, split="validation")
    weight_lookup = weights.set_index(["horizon", "model"])["weight"].to_dict()

    assert np.isclose(weights.groupby("horizon")["weight"].sum().to_numpy(), 1.0).all()
    assert (weights["weight"] >= 0.0).all()
    assert weight_lookup[("h1", "model_a")] > 0.99
    assert weight_lookup[("h2", "model_b")] > 0.99

    ensemble = build_constrained_horizon_stacking_ensemble(predictions, weights, split="test")

    assert ensemble["y_pred"].tolist() == [14.0, 15.0]
    diagnostics = stacking_weight_diagnostics(weights)
    assert diagnostics["effective_model_count"].between(1.0, 2.0).all()


def test_benjamini_hochberg_q_values_are_monotonic_and_bounded() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import benjamini_hochberg

    q_values = benjamini_hochberg([0.03, 0.001, 0.02, 0.8])

    assert np.all((0.0 <= q_values) & (q_values <= 1.0))
    sorted_by_p = q_values[np.argsort([0.03, 0.001, 0.02, 0.8])]
    assert sorted_by_p.tolist() == sorted(sorted_by_p.tolist())


def test_analysis_summary_does_not_require_optional_tabulate(tmp_path) -> None:
    from scripts.experiments.analyze_eu_ets_experiment_batch import _write_summary

    metrics = pd.DataFrame(
        [
            {
                "split": "validation",
                "model": "nhits_a",
                "horizon": "overall",
                "mae": 1.2,
                "rmse": 1.4,
                "rows": 10,
            }
        ]
    )

    _write_summary(metrics, pd.DataFrame(), pd.DataFrame(), tmp_path)

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# EU ETS Carbon Experiment Summary")
    assert "Validation Selection" in summary


def test_analysis_summary_reports_persistence_skill(tmp_path) -> None:
    from scripts.experiments.analyze_eu_ets_experiment_batch import _write_summary

    metrics = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "persistence",
                "model_family": "naive",
                "horizon": "overall",
                "mae": 2.0,
                "rmse": 2.2,
                "rows": 10,
                "skill_mae_vs_persistence": 0.0,
            },
            {
                "split": "test",
                "model": "direct_delta_tree",
                "model_family": "lightgbm",
                "horizon": "overall",
                "mae": 1.5,
                "rmse": 1.8,
                "rows": 10,
                "persistence_mae": 1.8,
                "skill_mae_vs_persistence": 0.25,
            },
        ]
    )

    _write_summary(metrics, pd.DataFrame(), pd.DataFrame(), tmp_path)

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Persistence Benchmark" in summary
    assert "direct_delta_tree beat persistence" in summary
    assert "persistence MAE 1.8" in summary
    assert "skill 0.25" in summary


def test_prediction_diagnostic_plots_are_written(tmp_path) -> None:
    from scripts.experiments.analyze_eu_ets_experiment_batch import _plot_prediction_diagnostics

    predictions = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "model_a",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "y_pred": 11.5,
            },
            {
                "split": "test",
                "model": "model_b",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 9.0,
                "y_pred": 9.5,
            },
        ]
    )
    lag_copy = pd.DataFrame(
        [
            {"split": "test", "model": "model_a", "near_origin_share_abs_le_0.10": 0.1},
            {"split": "test", "model": "model_b", "near_origin_share_abs_le_0.10": 0.8},
        ]
    )

    _plot_prediction_diagnostics(predictions, lag_copy, tmp_path)

    assert (tmp_path / "plots" / "predicted_move_vs_actual_move.png").exists()
    assert (tmp_path / "plots" / "lag_copy_diagnostics.png").exists()


def test_load_metric_batch_does_not_duplicate_overall_metrics_sidecar(tmp_path) -> None:
    from pjm_forecast.eu_ets_experiment_analysis import load_metric_batch

    predictions = pd.DataFrame(
        [
            {
                "split": "validation",
                "model": "tree_a",
                "horizon": 1,
                "y": 10.0,
                "y_pred": 11.0,
            }
        ]
    )
    metrics = pd.DataFrame(
        [
            {
                "split": "validation",
                "model": "tree_a",
                "horizon": "overall",
                "mae": 1.0,
            }
        ]
    )
    metrics.to_csv(tmp_path / "metrics.csv", index=False)
    metrics.to_csv(tmp_path / "overall_metrics.csv", index=False)

    loaded = load_metric_batch(tmp_path, predictions)

    assert len(loaded) == 1


def test_regime_diagnostics_skip_predictions_without_origin_y() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import regime_diagnostics

    predictions = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "nhits_missing_origin",
                "horizon": 1,
                "y": 10.0,
                "y_pred": 11.0,
            }
        ]
    )

    diagnostics = regime_diagnostics(predictions)

    assert diagnostics.empty


def test_regime_diagnostics_does_not_bucket_missing_origin_rows_when_other_models_have_origin_y() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import regime_diagnostics

    predictions = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "tree_with_origin",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "y_pred": 11.5,
            },
            {
                "split": "test",
                "model": "nhits_missing_origin",
                "horizon": 1,
                "origin_y": np.nan,
                "y": 10.0,
                "y_pred": 11.0,
            },
        ]
    )

    diagnostics = regime_diagnostics(predictions)

    assert set(diagnostics["model"]) == {"tree_with_origin"}


def test_metric_rows_report_relative_error_and_persistence_skill() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import metric_rows

    predictions = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "perfect_delta",
                "target_mode": "direct_delta",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "y_pred": 12.0,
            },
            {
                "split": "test",
                "model": "perfect_delta",
                "target_mode": "direct_delta",
                "horizon": 1,
                "origin_y": 20.0,
                "y": 18.0,
                "y_pred": 18.0,
            },
            {
                "split": "test",
                "model": "persistence",
                "target_mode": "persistence",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "y_pred": 10.0,
            },
            {
                "split": "test",
                "model": "persistence",
                "target_mode": "persistence",
                "horizon": 1,
                "origin_y": 20.0,
                "y": 18.0,
                "y_pred": 20.0,
            },
        ]
    )

    metrics = metric_rows(predictions)
    overall = metrics[metrics["horizon"].eq("overall")].set_index("model")

    assert overall.loc["perfect_delta", "target_mode"] == "direct_delta"
    assert overall.loc["perfect_delta", "relative_abs_error_pct"] == 0.0
    assert overall.loc["perfect_delta", "persistence_mae"] == 2.0
    assert overall.loc["perfect_delta", "skill_mae_vs_persistence"] == 1.0
    assert overall.loc["persistence", "mae"] == 2.0
    assert overall.loc["persistence", "skill_mae_vs_persistence"] == 0.0


def test_build_persistence_predictions_deduplicates_forecast_grid() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import build_persistence_predictions

    predictions = pd.DataFrame(
        [
            {
                "split": "validation",
                "model": "model_a",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 11.0,
                "y_pred": 10.5,
            },
            {
                "split": "validation",
                "model": "model_b",
                "origin_ds": "2024-01-01",
                "target_ds": "2024-01-02",
                "ds": "2024-01-02",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 11.0,
                "y_pred": 12.0,
            },
        ]
    )

    persistence = build_persistence_predictions(predictions)

    assert len(persistence) == 1
    row = persistence.iloc[0]
    assert row["model"] == "persistence"
    assert row["model_family"] == "naive"
    assert row["feature_set"] == "persistence"
    assert row["origin_y"] == 10.0
    assert row["y_pred"] == 10.0


def test_lag_copy_diagnostics_reports_near_origin_prediction_share() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import lag_copy_diagnostics

    predictions = pd.DataFrame(
        [
            {
                "split": "test",
                "model": "near_copy",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 11.0,
                "y_pred": 10.02,
            },
            {
                "split": "test",
                "model": "near_copy",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 13.0,
                "y_pred": 10.06,
            },
            {
                "split": "test",
                "model": "moves",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 13.0,
                "y_pred": 12.5,
            },
        ]
    )

    diagnostics = lag_copy_diagnostics(predictions, thresholds=(0.05, 0.10)).set_index("model")

    assert diagnostics.loc["near_copy", "near_origin_share_abs_le_0.05"] == 0.5
    assert diagnostics.loc["near_copy", "near_origin_share_abs_le_0.10"] == 1.0
    assert diagnostics.loc["moves", "mean_abs_predicted_move"] == 2.5
    assert diagnostics.loc["moves", "mean_abs_actual_move"] == 3.0


def test_h1_move_gate_fits_on_validation_and_applies_to_test() -> None:
    from pjm_forecast.eu_ets_experiment_analysis import apply_h1_move_gate, fit_h1_move_gate

    predictions = pd.DataFrame(
        [
            {
                "split": "validation",
                "model": "tree_a",
                "model_family": "xgboost",
                "feature_set": "combined_top30",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 10.1,
                "y_pred": 10.4,
            },
            {
                "split": "validation",
                "model": "tree_a",
                "model_family": "xgboost",
                "feature_set": "combined_top30",
                "horizon": 1,
                "origin_y": 10.0,
                "y": 12.0,
                "y_pred": 12.0,
            },
            {
                "split": "test",
                "model": "tree_a",
                "model_family": "xgboost",
                "feature_set": "combined_top30",
                "horizon": 1,
                "origin_y": 20.0,
                "y": 20.2,
                "y_pred": 20.4,
            },
            {
                "split": "test",
                "model": "tree_a",
                "model_family": "xgboost",
                "feature_set": "combined_top30",
                "horizon": 1,
                "origin_y": 20.0,
                "y": 22.0,
                "y_pred": 22.0,
            },
        ]
    )

    gate = fit_h1_move_gate(predictions, thresholds=[0.0, 0.5])
    gated = apply_h1_move_gate(predictions, gate, split="test")

    assert gate.set_index("model").loc["tree_a", "threshold"] == 0.5
    assert gated["model"].tolist() == ["tree_a_h1_move_gate", "tree_a_h1_move_gate"]
    assert gated["y_pred"].tolist() == [20.0, 22.0]
    assert gated["gate_applied"].tolist() == [True, False]
