#!/usr/bin/env python
"""Benchmark CPU FSE preprocessing on representative samples."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetNotFoundError, create_loader
from src.preprocessing.dataset_preprocessor import build_preprocessing_jobs
from src.preprocessing.fse import FSEPreprocessor
from src.utils.config import load_config, load_dataset_config, resolve_path
from src.utils.device import get_device_info


def select_samples(samples, limit: int):
    ordered = sorted(samples, key=lambda sample: sample.sample_id)
    if limit > 0 and limit < len(ordered):
        indices = sorted(set(np.linspace(0, len(ordered) - 1, num=limit, dtype=int)))
        return [ordered[index] for index in indices]
    return ordered


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark FSE preprocessing.")
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--limit", type=int, default=30, help="Representative samples per dataset/task")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--output",
        default="outputs/reports/preprocessing_benchmark.json",
    )
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)
    fse_block = pipeline_config.get("preprocessing", {}).get("fse", {})
    processor = FSEPreprocessor(fse_block)
    device_info = get_device_info()

    jobs = build_preprocessing_jobs(dataset_config, args.dataset)
    results: dict[str, dict] = {}

    for job in jobs:
        try:
            loader = create_loader(job["dataset_name"], job["config"])
        except DatasetNotFoundError as exc:
            print(f"Skipping {job['key']}: {exc}")
            continue
        if not loader.available:
            print(f"Skipping {job['key']}: unavailable")
            continue
        samples = select_samples(loader.load_samples(), args.limit)
        print(f"{job['key']}: benchmarking {len(samples)} images")

        for sample in samples[: args.warmup]:
            try:
                processor.process(sample.image_path)
            except Exception:
                pass

        success = 0
        failures = 0
        tracemalloc.start()
        start = time.perf_counter()
        for sample in samples:
            try:
                processor.process(sample.image_path)
                success += 1
            except Exception:
                failures += 1
        elapsed = time.perf_counter() - start
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results[job["key"]] = {
            "images_requested": len(samples),
            "images_processed": success,
            "failures": failures,
            "total_seconds": elapsed,
            "average_seconds_per_image": (elapsed / success) if success else None,
            "peak_python_allocated_mb": peak / (1024**2),
            "peak_python_allocated_bytes": peak,
            "cpu_gpu_comparison": "not_applicable_cpu_fse_only",
            "gpu_memory": None,
            "device": device_info,
        }
        print(
            f"  processed={success}, failed={failures}, total={elapsed:.3f}s, "
            f"avg={results[job['key']]['average_seconds_per_image']}"
        )

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(
            {
                "note": "CPU OpenCV FSE benchmark. GPU FSE is not implemented; CPU/GPU comparison is not applicable.",
                "device": device_info,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Benchmark report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
