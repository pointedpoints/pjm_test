from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from pjm_forecast.eu_ets_quality_zone import quality_zone_rows


def load_metric_files(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    if not frames:
        raise ValueError("At least one metric file is required.")
    return pd.concat(frames, ignore_index=True, sort=False)


def write_quality_zone_markdown(zones: pd.DataFrame, path: Path) -> None:
    candidates = zones.loc[zones["is_quality_zone"].fillna(False)].copy()
    lines = [
        "# EU ETS Neural Quantile Quality Zones",
        "",
        "## Validation Candidates",
        "",
    ]
    if candidates.empty:
        lines.append("No validation quality-zone candidates met the pre-declared rules.")
    else:
        display_columns = [
            column
            for column in [
                "split",
                "model",
                "model_family",
                "feature_set",
                "horizon",
                "pinball_skill_vs_baseline",
                "winkler_skill_vs_baseline",
                "coverage_0.10_0.90",
                "quantile_crossing_rate",
            ]
            if column in candidates.columns
        ]
        lines.append(candidates.loc[:, display_columns].to_markdown(index=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze EU ETS neural quantile quality zones.")
    parser.add_argument("--metrics-glob", required=True)
    parser.add_argument("--baseline-model", default="rolling_empirical")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = [Path(path) for path in glob.glob(args.metrics_glob, recursive=True)]
    metrics = load_metric_files(paths)
    zones = quality_zone_rows(metrics, baseline_model=args.baseline_model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    zones_path = args.output_dir / "quality_zones.csv"
    markdown_path = args.output_dir / "quality_zones.md"
    zones.to_csv(zones_path, index=False)
    write_quality_zone_markdown(zones, markdown_path)
    print(f"quality_zones: {zones_path}")
    print(f"summary: {markdown_path}")


if __name__ == "__main__":
    main()
