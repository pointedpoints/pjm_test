from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "experiments" / "run_hard_switch_tail_calibration.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_hard_switch_tail_calibration", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _context() -> pd.DataFrame:
    rows = []
    for ts in pd.date_range("2026-01-01", periods=6 * 24, freq="h"):
        high = ts.day in {4, 5, 6} and ts.hour in {16, 17, 18}
        y = 35.0 + 0.4 * ts.hour + (120.0 if high else 0.0)
        rows.append(
            {
                "ds": ts,
                "y": y,
                "spike_occurrence_score": 0.92 if high else 0.20 + 0.01 * ts.hour,
                "spike_magnitude_score": 0.85 if high else 0.08,
            }
        )
    return pd.DataFrame(rows)


def _prediction_frame(method: str) -> pd.DataFrame:
    rows = []
    for row in _context().itertuples(index=False):
        y = float(row.y)
        high = y > 100.0
        if method == "raw_only":
            center = y - (20.0 if high else 4.0)
            tail = 35.0 if high else 16.0
        elif method.startswith("hard_switch"):
            center = y - (18.0 if high else 4.5)
            tail = 34.0 if high else 15.0
        else:
            center = y - (34.0 if high else 3.5)
            tail = 22.0 if high else 14.0
        for quantile, offset in [
            (0.01, -24.0),
            (0.05, -18.0),
            (0.10, -11.0),
            (0.50, 0.0),
            (0.90, 10.0),
            (0.95, 16.0),
            (0.99, tail),
        ]:
            rows.append(
                {
                    "ds": row.ds,
                    "quantile": quantile,
                    "y": y,
                    "y_pred": center + offset,
                    "model": method,
                    "split": "validation",
                    "seed": 7,
                    "metadata": json.dumps({"forecast_day": str(row.ds.floor("D"))}),
                    "spike_occurrence_score": row.spike_occurrence_score,
                    "spike_magnitude_score": row.spike_magnitude_score,
                }
            )
    return pd.DataFrame(rows)


def test_require_tail_quantiles_accepts_needed_grid() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")

    quantiles = module.require_tail_quantiles(frame)

    assert quantiles == [0.5, 0.9, 0.95, 0.99]


def test_require_tail_quantiles_rejects_missing_q99() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")
    frame = frame.loc[~np.isclose(frame["quantile"], 0.99)].copy()

    try:
        module.require_tail_quantiles(frame)
    except ValueError as exc:
        assert "Required quantile 0.99 is missing" in str(exc)
    else:
        raise AssertionError("missing q99 should fail")


def test_fit_tail_offsets_uses_positive_residuals_only() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")

    offsets = module.fit_tail_offsets(frame, residual_quantile=0.70)

    assert set(offsets) == {"0.9", "0.95", "0.99"}
    assert all(value >= 0.0 for value in offsets.values())
    assert offsets["0.99"] <= offsets["0.9"] + 50.0


def test_apply_tail_calibration_changes_only_tail_quantiles_and_preserves_q50() -> None:
    module = _load_script_module()
    frame = _prediction_frame("raw_only")
    original_q50 = frame.loc[np.isclose(frame["quantile"], 0.50), ["ds", "y_pred"]].copy()
    params = module.TailCalibrationParams(
        base_method="raw_only",
        calibrated_method="raw_only_tail_calibrated",
        gate_multiplier="global",
        residual_quantile=0.70,
        offsets={"0.9": 2.0, "0.95": 4.0, "0.99": 8.0},
    )

    calibrated, repair = module.apply_tail_calibration(frame, params, split_name="validation_select")

    new_q50 = calibrated.loc[np.isclose(calibrated["quantile"], 0.50), ["ds", "y_pred"]].copy()
    pd.testing.assert_frame_equal(original_q50.reset_index(drop=True), new_q50.reset_index(drop=True))
    assert calibrated.loc[np.isclose(calibrated["quantile"], 0.99), "y_pred"].mean() > frame.loc[np.isclose(frame["quantile"], 0.99), "y_pred"].mean()
    assert repair["crossing_after_count"] == 0
    assert calibrated["model"].eq("raw_only_tail_calibrated").all()


def test_hard_switch_candidate_params_include_daily_hourly_and_max() -> None:
    module = _load_script_module()
    selected = {
        "day_threshold_quantile": 0.7,
        "day_threshold_value": 0.8,
        "hour_threshold_quantile": 0.7,
        "hour_threshold_value": 0.7,
        "k": 2.0,
    }

    params = module.hard_switch_candidate_params(selected)
    methods = {item.method for item in params}

    assert {"hard_switch_daily", "hard_switch_hourly", "hard_switch_max_daily_hourly"} <= methods
    assert all(item.hard_switch for item in params)


def test_build_base_frames_contains_raw_selected_and_hard_switches() -> None:
    module = _load_script_module()
    winsor = _prediction_frame("selected_morph")
    raw = _prediction_frame("raw_only")
    selected_params = {
        "method": "uniform_morph_max_daily_hourly",
        "gate_type": "max_daily_hourly",
        "day_threshold_quantile": 0.7,
        "day_threshold_value": 0.8,
        "hour_threshold_quantile": 0.7,
        "hour_threshold_value": 0.7,
        "k": 2.0,
        "q_scale_template": "uniform",
        "hard_switch": False,
    }

    frames, repairs = module.build_base_frames(winsor, raw, selected_params, split_name="validation_select")

    assert {"raw_only", "selected_morph", "hard_switch_daily", "hard_switch_hourly", "hard_switch_max_daily_hourly"} <= set(frames)
    assert repairs["hard_switch_daily"]["crossing_after_count"] == 0


def test_generate_calibration_candidates_keeps_raw_and_hard_switch_methods() -> None:
    module = _load_script_module()
    frames = {
        "raw_only": _prediction_frame("raw_only"),
        "hard_switch_daily": _prediction_frame("hard_switch_daily"),
        "hard_switch_hourly": _prediction_frame("hard_switch_hourly"),
        "hard_switch_max_daily_hourly": _prediction_frame("hard_switch_max_daily_hourly"),
        "selected_morph": _prediction_frame("selected_morph"),
    }

    candidates = module.generate_calibration_candidates(frames, residual_quantile_grid=(0.5,))
    names = {candidate.calibrated_method for candidate in candidates}
    gate_names = {candidate.gate_multiplier for candidate in candidates}

    assert "raw_only_tail_calibrated" in names
    assert "hard_switch_daily_tail_calibrated" in names  # hard_daily is the self-gate, stripped
    assert "hard_switch_daily_hard_max_daily_hourly_tail_calibrated" in names
    assert "hard_switch_hourly_tail_calibrated" in names  # hard_hourly is the self-gate
    assert "hard_switch_hourly_hard_max_daily_hourly_tail_calibrated" in names
    assert "hard_switch_max_daily_hourly_tail_calibrated" in names  # hard_max_daily_hourly is the self-gate
    assert "hard_switch_max_daily_hourly_hard_daily_tail_calibrated" in names
    assert "hard_switch_max_daily_hourly_hard_hourly_tail_calibrated" in names
    assert all("selected_morph" not in candidate.base_method for candidate in candidates)
    # no legacy "hard" gate in candidates
    assert "hard" not in gate_names


def test_selection_objective_penalizes_normal_width_bloat() -> None:
    module = _load_script_module()
    baseline = {
        "normal_day_pinball": 2.0,
        "normal_day_width_98_mean": 20.0,
    }
    good = {
        "pinball_q90_q95_q99": 3.0,
        "q99_underprediction_mean": 4.0,
        "q99_underprediction_max": 12.0,
        "coverage_98": 0.96,
        "normal_day_pinball": 2.0,
        "normal_day_width_98_mean": 21.0,
    }
    bloated = dict(good, normal_day_width_98_mean=40.0)

    assert module.selection_objective(good, baseline)["objective"] < module.selection_objective(bloated, baseline)["objective"]


def test_select_best_calibration_uses_calib_offsets_and_select_metrics() -> None:
    module = _load_script_module()
    calib_frames = {
        "raw_only": _prediction_frame("raw_only"),
        "hard_switch_daily": _prediction_frame("hard_switch_daily"),
        "selected_morph": _prediction_frame("selected_morph"),
    }
    select_frames = {
        "raw_only": _prediction_frame("raw_only"),
        "hard_switch_daily": _prediction_frame("hard_switch_daily"),
        "selected_morph": _prediction_frame("selected_morph"),
    }

    best, grid, calibrated_frames, repairs = module.select_best_calibration(
        calib_frames,
        select_frames,
        residual_quantile_grid=(0.5, 0.7),
        split_name="validation_select",
    )

    assert best.base_method in {"raw_only", "hard_switch_daily"}
    assert not grid.empty
    assert best.calibrated_method in calibrated_frames
    assert best.calibrated_method in repairs
    assert grid["split"].eq("validation_select").all()


# ---------------------------------------------------------------------------
# Phase2.1 gate-aware bug tests
# ---------------------------------------------------------------------------


def test_gate_multiplier_series_with_selected_params_uses_proper_gates() -> None:
    """Bug #1: gate_multiplier_series must receive selected_params so
    add_risk_columns computes non-NaN gates. daily/hourly fillna(1.0) should
    produce globally-varying (not global-constant) multipliers.
    max_daily_hourly should differ from daily/hourly via its fillna(0.0).
    """
    module = _load_script_module()
    frame = _prediction_frame("raw_only")
    # real Phase1.1 selected_params with day and hour thresholds
    selected_params = {
        "day_threshold_value": 0.85,
        "hour_threshold_value": 0.76,
        "k": 2.0,
    }

    global_series = module.gate_multiplier_series(frame, "global", selected_params)
    daily_series = module.gate_multiplier_series(frame, "daily", selected_params)
    hourly_series = module.gate_multiplier_series(frame, "hourly", selected_params)
    max_series = module.gate_multiplier_series(frame, "max_daily_hourly", selected_params)
    hard_daily_series = module.gate_multiplier_series(frame, "hard_daily", selected_params)
    hard_hourly_series = module.gate_multiplier_series(frame, "hard_hourly", selected_params)
    hard_max_series = module.gate_multiplier_series(frame, "hard_max_daily_hourly", selected_params)

    # global is all 1.0
    assert np.allclose(global_series.to_numpy(dtype=float), 1.0)

    # daily is not all 1.0 and not all same as global — means gates are working
    assert not np.allclose(daily_series.to_numpy(dtype=float), 1.0)
    assert not np.allclose(hourly_series.to_numpy(dtype=float), 1.0)
    # daily and hourly differ (different thresholds)
    assert not np.allclose(daily_series.to_numpy(dtype=float), hourly_series.to_numpy(dtype=float))
    # max is >= both daily and hourly (element-wise)
    d_np = daily_series.to_numpy(dtype=float)
    h_np = hourly_series.to_numpy(dtype=float)
    m_np = max_series.to_numpy(dtype=float)
    assert np.all(m_np >= d_np - 1e-12)
    assert np.all(m_np >= h_np - 1e-12)
    # daily and hourly should NOT be identical
    assert not np.allclose(d_np, h_np)

    # ── hard_ variants: binary 0/1 only ──
    hd_np = hard_daily_series.to_numpy(dtype=float)
    hh_np = hard_hourly_series.to_numpy(dtype=float)
    hm_np = hard_max_series.to_numpy(dtype=float)
    for arr, label in [(hd_np, "hard_daily"), (hh_np, "hard_hourly"), (hm_np, "hard_max_daily_hourly")]:
        unique = np.unique(arr)
        assert set(unique) <= {0.0, 1.0}, f"{label} should be binary, got {unique}"
        assert not np.allclose(arr, 0.0), f"{label} should not be all-zero"
        assert not np.allclose(arr, 1.0), f"{label} should not be all-one"

    # hard_daily and hard_hourly differ (different thresholds → different binary masks)
    assert not np.allclose(hd_np, hh_np), "hard_daily and hard_hourly should differ"

    # hard_max >= each of them elementwise
    assert np.all(hm_np >= hd_np - 1e-12)
    assert np.all(hm_np >= hh_np - 1e-12)

    # legacy "hard" == hard_daily
    leg_series = module.gate_multiplier_series(frame, "hard", selected_params)
    assert np.allclose(leg_series.to_numpy(dtype=float), hd_np), "legacy 'hard' alias should match hard_daily"


def test_gate_multiplier_series_no_selected_params_degrades_properly() -> None:
    """Without selected_params, add_risk_columns produces NaN gates.
    daily/hourly fillna(1.0) = all 1.0 (same as global).
    max_daily_hourly fillna(0.0) = all 0.0 (not all 1.0 — degrades differently).
    """
    module = _load_script_module()
    frame = _prediction_frame("raw_only")

    # call without selected_params — old buggy behaviour
    global_series = module.gate_multiplier_series(frame, "global")
    daily_series = module.gate_multiplier_series(frame, "daily")
    hourly_series = module.gate_multiplier_series(frame, "hourly")
    max_series = module.gate_multiplier_series(frame, "max_daily_hourly")

    assert np.allclose(global_series.to_numpy(dtype=float), 1.0)
    # daily/hourly fillna(1.0) = all 1.0
    assert np.allclose(daily_series.to_numpy(dtype=float), 1.0)
    assert np.allclose(hourly_series.to_numpy(dtype=float), 1.0)
    # max_daily_hourly fillna(0.0) = all 0.0
    assert np.allclose(max_series.to_numpy(dtype=float), 0.0)


def test_gate_multiplier_hard_uses_active_mask_not_constant_one() -> None:
    """Bug #2: "hard" multiplier for hard_switch base_methods should return
    the gate active mask (0 or 1 based on risk >= threshold), not always 1.0.
    """
    module = _load_script_module()
    frame = _prediction_frame("hard_switch_daily")
    # These params match the hard_switch daily: day_threshold_value 0.85
    selected_params = {
        "day_threshold_value": 0.85,
        "k": 2.0,
    }

    hard_series = module.gate_multiplier_series(frame, "hard", selected_params)
    values = hard_series.to_numpy(dtype=float)

    # Hard should produce binary 0/1, not all 1.0
    assert np.all(np.logical_or(np.isclose(values, 0.0), np.isclose(values, 1.0)))
    assert not np.allclose(values, 1.0), "hard should NOT be all 1.0"
    assert not np.allclose(values, 0.0), "hard should NOT be all 0.0"
    # At least some active hours
    assert values.sum() > 0


def test_hard_switch_tail_calibration_candidates_have_different_metrics() -> None:
    """Integration: with gate-aware calibration, candidates using different
    gate_multiplier modes should produce DIFFERENT metrics (not all identical
    per base_method as in Phase2 buggy run)."""
    module = _load_script_module()
    # Need real Phase1 selected_params for add_risk_columns
    selected_params_payload = {
        "method": "uniform_morph_max_daily_hourly",
        "gate_type": "max_daily_hourly",
        "day_threshold_quantile": 0.7,
        "day_threshold_value": 0.85,
        "hour_threshold_quantile": 0.7,
        "hour_threshold_value": 0.76,
        "k": 2.0,
        "q_scale_template": "uniform",
        "hard_switch": False,
    }

    calib_frame = _prediction_frame("raw_only")

    # Generate calibration candidates from raw_only with a rich grid
    candidates = module.generate_calibration_candidates(
        {"raw_only": calib_frame, "hard_switch_daily": _prediction_frame("hard_switch_daily"),
         "hard_switch_hourly": _prediction_frame("hard_switch_hourly"),
         "hard_switch_max_daily_hourly": _prediction_frame("hard_switch_max_daily_hourly")},
        residual_quantile_grid=(0.70, 0.90),
    )

    # Now apply them on a select frame; with the fix, different gate multipliers
    # should produce different predictions
    select_frame = _prediction_frame("raw_only")

    metrics_sets: dict[str, float] = {}
    for cand in candidates:
        # use apply_tail_calibration — but it needs selected_params
        # We'll call gate_multiplier_series directly and measure outputs
        raw_mult = module.gate_multiplier_series(
            select_frame, cand.gate_multiplier, selected_params_payload
        )
        metrics_sets[cand.calibrated_method] = float(raw_mult.mean())

    # Group by base_method
    raw_only_results = {k: v for k, v in metrics_sets.items() if "raw_only" in k and "hard_switch" not in k}
    # With the fix, different gate_multiplier modes should have different mean multipliers
    unique_means = set(round(v, 6) for v in raw_only_results.values())
    assert len(unique_means) >= 2, (
        f"Expected at least 2 distinct mean gate values across modes, got {unique_means}"
    )

    # hard candidates (hard_daily, hard_hourly, hard_max_daily_hourly) should show
    # at least some variation — not all 0, not all 1
    hard_results = {k: v for k, v in metrics_sets.items() if "hard_switch" in k}
    hard_vals = list(hard_results.values())
    assert 0.0 < min(hard_vals) < max(hard_vals) < 1.0, (
        f"hard gate variant means should span (0,1), got range [{min(hard_vals):.4f}, {max(hard_vals):.4f}]"
    )


def test_run_writes_phase2_artifacts(tmp_path: Path) -> None:
    module = _load_script_module()
    phase1_dir = tmp_path / "phase1"
    phase1_dir.mkdir()
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    feature = _context()
    feature_path = input_dir / "feature_store.parquet"
    feature.to_parquet(feature_path, index=False)
    for name, method in [
        ("winsor_validation", "selected_morph"),
        ("winsor_test", "selected_morph"),
        ("raw_validation", "raw_only"),
        ("raw_test", "raw_only"),
    ]:
        path = input_dir / f"{name}.parquet"
        _prediction_frame(method).to_parquet(path, index=False)
    payload = {
        "selected_params": {
            "method": "uniform_morph_max_daily_hourly",
            "gate_type": "max_daily_hourly",
            "day_threshold_quantile": 0.7,
            "day_threshold_value": 0.8,
            "hour_threshold_quantile": 0.7,
            "hour_threshold_value": 0.7,
            "k": 2.0,
            "q_scale_template": "uniform",
            "hard_switch": False,
        },
        "input_files": {
            "winsor_validation": str(input_dir / "winsor_validation.parquet"),
            "winsor_test": str(input_dir / "winsor_test.parquet"),
            "raw_validation": str(input_dir / "raw_validation.parquet"),
            "raw_test": str(input_dir / "raw_test.parquet"),
            "feature_store": str(feature_path),
        },
    }
    (phase1_dir / "best_params.json").write_text(json.dumps(payload), encoding="utf-8")
    output_dir = tmp_path / "out"

    module.run(phase1_dir, output_dir)

    required = [
        "calibration_candidates_validation_select.csv",
        "test_metrics.csv",
        "scorecard.csv",
        "tail_calibration_params.json",
        "repair_stats.csv",
        "hard_switch_tail_calibrated_validation_select.parquet",
        "hard_switch_tail_calibrated_test.parquet",
        "raw_tail_calibrated_validation_select.parquet",
        "raw_tail_calibrated_test.parquet",
        "REPORT.md",
    ]
    for name in required:
        path = output_dir / name
        assert path.exists(), name
        assert path.stat().st_size > 0, name
