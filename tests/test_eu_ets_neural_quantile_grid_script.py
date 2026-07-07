from __future__ import annotations


def test_build_neural_quantile_grid_has_expected_screen_size() -> None:
    from scripts.experiments.run_eu_ets_neural_quantile_grid import build_neural_quantile_grid

    grid = build_neural_quantile_grid(
        horizons=[5, 10],
        models=["nhits", "nbeatsx"],
        feature_sets=["auction", "auction_ohlcv"],
        input_sizes=[7, 14],
        losses=["mqloss"],
        seeds=[7],
    )

    assert len(grid) == 16
    assert grid[0]["quantiles"] == "0.1,0.5,0.9"
    assert grid[0]["split"] == "validation"


def test_command_for_row_includes_training_overrides(tmp_path) -> None:
    from scripts.experiments.run_eu_ets_neural_quantile_grid import command_for_row

    row = {
        "split": "validation",
        "horizon": 10,
        "model": "nhits",
        "feature_set": "auction",
        "input_size": 14,
        "loss_name": "mqloss",
        "seed": 7,
        "quantiles": "0.1,0.5,0.9",
    }

    command = command_for_row(
        row,
        output_dir=tmp_path,
        max_steps=25,
        max_origins=60,
        batch_size=8,
        windows_batch_size=64,
    )

    assert command[0].endswith("python.exe")
    assert "--max-steps" in command
    assert command[command.index("--max-steps") + 1] == "25"
    assert "--max-origins" in command
    assert command[command.index("--max-origins") + 1] == "60"
