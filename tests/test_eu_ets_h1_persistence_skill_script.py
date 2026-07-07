from __future__ import annotations

import pandas as pd


def test_h1_persistence_skill_script_writes_gate_outputs(tmp_path) -> None:
    from scripts.experiments import analyze_eu_ets_h1_persistence_skill as script

    input_dir = tmp_path / "runs"
    run_dir = input_dir / "tree_a"
    output_dir = tmp_path / "analysis"
    run_dir.mkdir(parents=True)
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
    predictions.to_csv(run_dir / "predictions.csv", index=False)

    script.run_analysis(input_dir, output_dir, thresholds=[0.0, 0.5])

    gate = pd.read_csv(output_dir / "h1_gate_diagnostics.csv")
    gated = pd.read_csv(output_dir / "h1_gated_predictions.csv")
    metrics = pd.read_csv(output_dir / "h1_metrics.csv")
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")

    assert gate.set_index("model").loc["tree_a", "threshold"] == 0.5
    assert gated["y_pred"].tolist() == [20.0, 22.0]
    assert set(metrics["horizon"]) == {"h1", "overall"}
    assert "Best Test H1" in summary
    assert "Persistence Benchmark" in summary
