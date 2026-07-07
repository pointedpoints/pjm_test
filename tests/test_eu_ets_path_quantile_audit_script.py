from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


def test_build_preflight_report_counts_horizon_safe_training_rows() -> None:
    from scripts.experiments import audit_eu_ets_path_quantile_protocol as script

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=7, freq="D"),
            "split": ["train", "train", "train", "train", "validation", "holdout", "holdout"],
            "y": [10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0],
            "y_h1": [11.0, 13.0, 16.0, 20.0, 25.0, 31.0, float("nan")],
            "y_h2": [13.0, 16.0, 20.0, 25.0, 31.0, float("nan"), float("nan")],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        }
    )

    report = script.build_preflight_report(
        frame,
        feature_columns=["feat"],
        horizons=(1, 2),
        train_window_rows=4,
        min_train_rows=2,
    )

    dataset = report["dataset"]
    assert dataset["rows"] == 7
    assert dataset["date_min"] == "2024-01-01"
    assert dataset["split_counts"] == {"holdout": 2, "train": 4, "validation": 1}

    h2_validation = report["horizon_audit"].loc[
        lambda rows: rows["split"].eq("validation") & rows["horizon"].eq(2)
    ].iloc[0]
    assert h2_validation["origins"] == 1
    assert h2_validation["target_available_origins"] == 1
    assert h2_validation["min_safe_train_rows"] == 3
    assert h2_validation["max_safe_train_rows"] == 3
    assert h2_validation["min_train_ready_origins"] == 1


def test_build_preflight_report_flags_suspicious_future_features() -> None:
    from scripts.experiments import audit_eu_ets_path_quantile_protocol as script

    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=3, freq="D"),
            "split": ["train", "validation", "holdout"],
            "y": [10.0, 11.0, 12.0],
            "y_h1": [11.0, 12.0, float("nan")],
            "futr_auction_h1": [1, 0, 1],
            "futr_auction_volume_h1_tco2": [100.0, 0.0, 200.0],
            "future_auction_price_h1": [10.5, 11.5, 12.5],
        }
    )

    report = script.build_preflight_report(
        frame,
        feature_columns=["futr_auction_h1", "futr_auction_volume_h1_tco2", "future_auction_price_h1", "missing_feature"],
        horizons=(1,),
        train_window_rows=2,
        min_train_rows=1,
    )

    feature_audit = report["feature_audit"]
    assert feature_audit.loc[feature_audit["feature"].eq("futr_auction_h1"), "status"].item() == "allowed_known_future"
    assert (
        feature_audit.loc[feature_audit["feature"].eq("futr_auction_volume_h1_tco2"), "status"].item()
        == "allowed_known_future"
    )
    assert (
        feature_audit.loc[feature_audit["feature"].eq("future_auction_price_h1"), "status"].item()
        == "suspicious_future_leakage"
    )
    assert feature_audit.loc[feature_audit["feature"].eq("missing_feature"), "status"].item() == "missing"
    assert "future_auction_price_h1" in report["warnings"]


def test_infer_feature_columns_excludes_protocol_columns_and_targets() -> None:
    from scripts.experiments import audit_eu_ets_path_quantile_protocol as script

    frame = pd.DataFrame(
        {
            "unique_id": ["eua"],
            "ds": ["2024-01-01"],
            "split": ["train"],
            "y": [10.0],
            "y_h1": [11.0],
            "origin_high_low_range": [0.3],
            "futr_auction_h1": [1],
        }
    )

    assert script.infer_feature_columns(frame) == ["origin_high_low_range", "futr_auction_h1"]


def test_audit_cli_writes_report_files(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=5, freq="D"),
            "split": ["train", "train", "train", "validation", "holdout"],
            "y": [10.0, 11.0, 12.0, 13.0, 14.0],
            "y_h1": [11.0, 12.0, 13.0, 14.0, float("nan")],
            "feat": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    input_path = tmp_path / "supervised.csv"
    output_dir = tmp_path / "audit"
    frame.to_csv(input_path, index=False)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/experiments/audit_eu_ets_path_quantile_protocol.py",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--features",
            "feat",
            "--horizons",
            "1",
            "--train-window-rows",
            "3",
            "--min-train-rows",
            "2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "preflight_report.json").exists()
    assert (output_dir / "preflight_report.md").exists()
    assert (output_dir / "horizon_audit.csv").exists()
    assert (output_dir / "feature_audit.csv").exists()

    payload = json.loads((output_dir / "preflight_report.json").read_text(encoding="utf-8"))
    assert payload["dataset"]["rows"] == 5
    assert payload["horizon_audit"][0]["split"] == "validation"
