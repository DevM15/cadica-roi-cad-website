#!/usr/bin/env python
"""Generate original / Gaussian / FSE comparison figures and image metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetNotFoundError, create_loader
from src.evaluation.preprocessing_metrics import (
    aggregate_metrics,
    compare_preprocessing,
    create_comparison_figure,
)
from src.preprocessing.dataset_preprocessor import build_preprocessing_jobs
from src.preprocessing.fse import FSEPreprocessor
from src.utils.config import load_config, load_dataset_config, resolve_path


def select_visual_samples(samples, limit: int):
    ordered = sorted(samples, key=lambda sample: sample.sample_id)
    annotated = [sample for sample in ordered if sample.annotations]
    pool = annotated or ordered
    if limit > 0 and limit < len(pool):
        indices = sorted(set(np.linspace(0, len(pool) - 1, num=limit, dtype=int)))
        return [pool[index] for index in indices]
    return pool


def main() -> int:
    parser = argparse.ArgumentParser(description="Create FSE visual comparisons.")
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--limit", type=int, default=3, help="Figures per dataset/task")
    parser.add_argument(
        "--output-dir",
        default="outputs/figures/preprocessing",
        help="Figure output directory",
    )
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)
    fse_block = pipeline_config.get("preprocessing", {}).get("fse", {})
    processor = FSEPreprocessor(fse_block)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_preprocessing_jobs(dataset_config, args.dataset)
    all_metrics: dict[str, dict] = {}
    generated: list[str] = []

    for job in jobs:
        try:
            loader = create_loader(job["dataset_name"], job["config"])
        except DatasetNotFoundError as exc:
            print(f"Skipping {job['key']}: {exc}")
            continue
        if not loader.available:
            print(f"Skipping {job['key']}: unavailable at {loader.root}")
            continue
        samples = select_visual_samples(loader.load_samples(), args.limit)
        print(f"{job['key']}: generating {len(samples)} comparison figure(s)")
        job_metrics = []
        for sample in samples:
            try:
                stages = processor.process(sample.image_path, return_stages=True)
            except Exception as exc:
                print(f"  failed {sample.sample_id}: {exc}")
                continue
            import time

            start = time.perf_counter()
            processor.process(sample.image_path)
            elapsed = time.perf_counter() - start
            metrics = compare_preprocessing(stages["original"], stages["gaussian"], stages["fse"], elapsed)
            safe_id = sample.sample_id.replace("/", "_").replace("\\", "_")
            figure_path = output_dir / f"{job['key'].replace('/', '_')}_{safe_id}.png"
            title = f"{job['key']} — {sample.sample_id}"
            create_comparison_figure(
                stages["original"],
                stages["gaussian"],
                stages["fse"],
                figure_path,
                title=title,
                metrics=metrics,
                histogram=True,
            )
            generated.append(str(figure_path))
            job_metrics.append(metrics)
            print(
                f"  {figure_path.name}: mean {metrics['statistics']['original']['mean']:.2f}"
                f" -> {metrics['statistics']['fse']['mean']:.2f}, "
                f"std {metrics['statistics']['original']['std']:.2f}"
                f" -> {metrics['statistics']['fse']['std']:.2f}, warnings={metrics['warnings']}"
            )
        all_metrics[job["key"]] = {
            "samples": len(job_metrics),
            "aggregate": aggregate_metrics(job_metrics),
            "per_sample": job_metrics,
        }

    metrics_path = output_dir / "preprocessing_visual_metrics.json"
    metrics_path.write_text(
        json.dumps(all_metrics, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"\nFigures: {len(generated)}")
    print(f"Metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
