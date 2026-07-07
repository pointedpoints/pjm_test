from __future__ import annotations

import numpy as np
import pandas as pd


def test_sample_residual_copula_paths_preserves_origin_and_horizon_shape() -> None:
    from pjm_forecast.eu_ets_scenario_paths import sample_residual_copula_paths

    quantiles = pd.DataFrame(
        [
            {"origin_ds": "2024-02-01", "horizon": 1, "quantile": 0.1, "y_pred": 9.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 1, "quantile": 0.5, "y_pred": 10.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 1, "quantile": 0.9, "y_pred": 11.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "quantile": 0.1, "y_pred": 8.0, "y": 12.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "quantile": 0.5, "y_pred": 10.0, "y": 12.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "quantile": 0.9, "y_pred": 12.0, "y": 12.0},
        ]
    )
    residual_paths = np.array([[-1.0, -2.0], [1.0, 2.0]], dtype=float)

    scenarios = sample_residual_copula_paths(
        quantiles,
        residual_paths=residual_paths,
        n_paths=2,
        random_seed=1,
    )

    assert len(scenarios) == 4
    assert sorted(scenarios["scenario_id"].unique().tolist()) == [0, 1]
    assert scenarios.groupby("scenario_id")["horizon"].apply(list).tolist() == [[1, 2], [1, 2]]


def test_scenario_metric_rows_reports_energy_and_nearest_distance() -> None:
    from pjm_forecast.eu_ets_scenario_paths import scenario_metric_rows

    scenarios = pd.DataFrame(
        [
            {"origin_ds": "2024-02-01", "horizon": 1, "scenario_id": 0, "y_scenario": 10.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "scenario_id": 0, "y_scenario": 12.0, "y": 12.0},
            {"origin_ds": "2024-02-01", "horizon": 1, "scenario_id": 1, "y_scenario": 13.0, "y": 11.0},
            {"origin_ds": "2024-02-01", "horizon": 2, "scenario_id": 1, "y_scenario": 14.0, "y": 12.0},
        ]
    )

    metrics = scenario_metric_rows(scenarios)
    row = metrics.iloc[0]

    assert row["scenario_paths"] == 2
    assert row["origins"] == 1
    assert row["nearest_scenario_l2"] == 1.0
    assert row["energy_score"] > 0.0
