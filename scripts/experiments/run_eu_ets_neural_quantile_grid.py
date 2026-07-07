from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


DEFAULT_HORIZONS = [5, 10, 20]
DEFAULT_MODELS = ["nhits", "nbeatsx"]
DEFAULT_FEATURE_SETS = ["auction", "auction_ohlcv"]
DEFAULT_INPUT_SIZES = [7, 14, 21, 35]
DEFAULT_LOSSES = ["mqloss", "huber_mqloss"]
DEFAULT_SEEDS = [7]
DEFAULT_QUANTILES = "0.1,0.5,0.9"


def build_neural_quantile_grid(
    *,
    horizons: list[int],
    models: list[str],
    feature_sets: list[str],
    input_sizes: list[int],
    losses: list[str],
    seeds: list[int],
    splits: list[str] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in splits or ["validation"]:
        for horizon in horizons:
            for model in models:
                for feature_set in feature_sets:
                    for input_size in input_sizes:
                        for loss_name in losses:
                            for seed in seeds:
                                rows.append(
                                    {
                                        "split": split,
                                        "horizon": int(horizon),
                                        "model": model,
                                        "feature_set": feature_set,
                                        "input_size": int(input_size),
                                        "loss_name": loss_name,
                                        "seed": int(seed),
                                        "quantiles": DEFAULT_QUANTILES,
                                    }
                                )
    return rows


def command_for_row(
    row: dict[str, object],
    *,
    output_dir: Path,
    max_steps: int | None = None,
    max_origins: int | None = None,
    batch_size: int | None = None,
    windows_batch_size: int | None = None,
) -> list[str]:
    run_name = (
        f"{row['split']}_{row['model']}_{row['feature_set']}"
        f"_h{row['horizon']}_input{row['input_size']}_{row['loss_name']}_seed{row['seed']}"
    )
    command = [
        sys.executable,
        str(Path("scripts") / "experiments" / "train_eu_ets_secondary_neural.py"),
        "--model",
        str(row["model"]),
        "--split",
        str(row["split"]),
        "--horizon",
        str(row["horizon"]),
        "--input-size",
        str(row["input_size"]),
        "--loss-name",
        str(row["loss_name"]),
        "--quantiles",
        str(row["quantiles"]),
        "--seed",
        str(row["seed"]),
        "--feature-set",
        str(row["feature_set"]),
        "--output-dir",
        str(output_dir / run_name),
    ]
    if max_steps is not None:
        command.extend(["--max-steps", str(int(max_steps))])
    if max_origins is not None:
        command.extend(["--max-origins", str(int(max_origins))])
    if batch_size is not None:
        command.extend(["--batch-size", str(int(batch_size))])
    if windows_batch_size is not None:
        command.extend(["--windows-batch-size", str(int(windows_batch_size))])
    return command


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or dry-run the EU ETS neural quantile grid.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts_experiments/eu_ets_neural_quantile_quality_zone"))
    parser.add_argument("--split", choices=["validation", "test", "all"], default="all")
    parser.add_argument("--horizons", type=parse_int_list, default=DEFAULT_HORIZONS)
    parser.add_argument("--models", type=parse_str_list, default=DEFAULT_MODELS)
    parser.add_argument("--feature-sets", type=parse_str_list, default=DEFAULT_FEATURE_SETS)
    parser.add_argument("--input-sizes", type=parse_int_list, default=DEFAULT_INPUT_SIZES)
    parser.add_argument("--losses", type=parse_str_list, default=DEFAULT_LOSSES)
    parser.add_argument("--seeds", type=parse_int_list, default=DEFAULT_SEEDS)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-origins", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--windows-batch-size", type=int, default=None)
    parser.add_argument("--execute", action="store_true", help="Run training commands. Omit for manifest-only dry run.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = ["validation", "test"] if args.split == "all" else [args.split]
    rows = build_neural_quantile_grid(
        horizons=args.horizons,
        models=args.models,
        feature_sets=args.feature_sets,
        input_sizes=args.input_sizes,
        losses=args.losses,
        seeds=args.seeds,
        splits=splits,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame(rows)
    command_kwargs = {
        "max_steps": args.max_steps,
        "max_origins": args.max_origins,
        "batch_size": args.batch_size,
        "windows_batch_size": args.windows_batch_size,
    }
    manifest["command"] = [" ".join(command_for_row(row, output_dir=args.output_dir, **command_kwargs)) for row in rows]
    manifest_path = args.output_dir / "run_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"manifest: {manifest_path}")
    print(f"rows: {len(manifest)}")

    if not args.execute:
        print("dry_run: true")
        return

    for row in rows:
        subprocess.run(command_for_row(row, output_dir=args.output_dir, **command_kwargs), check=True)


if __name__ == "__main__":
    main()
