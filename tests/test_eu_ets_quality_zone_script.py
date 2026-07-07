from __future__ import annotations

import pandas as pd


def test_load_metric_files_concatenates_csvs(tmp_path) -> None:
    from scripts.experiments.analyze_eu_ets_quality_zones import load_metric_files

    first = tmp_path / "a_metrics.csv"
    second = tmp_path / "b_metrics.csv"
    pd.DataFrame([{"model": "a", "split": "validation"}]).to_csv(first, index=False)
    pd.DataFrame([{"model": "b", "split": "test"}]).to_csv(second, index=False)

    loaded = load_metric_files([first, second])

    assert loaded["model"].tolist() == ["a", "b"]
