#!/usr/bin/env python
"""Run resumable FSE preprocessing for CADICA and ARCADE tasks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetNotFoundError
from src.preprocessing.dataset_preprocessor import (
    DatasetPreprocessor,
    PreprocessingSettings,
    build_preprocessing_jobs,
)
from src.utils.config import load_config, load_dataset_config, resolve_path
from src.utils.device import get_device_info


def main() -> int:
    parser = argparse.ArgumentParser(description="FSE preprocessing for CADICA and ARCADE.")
    parser.add_argument("--config-dir", default=None, help="Directory containing YAML configs")
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="CADICA, ARCADE_stenosis, ARCADE_syntax (repeatable); default: all enabled",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evenly spaced sample cap per job (0 = all)")
    parser.add_argument("--split", default="all", choices=["all", "train", "test"], help="Split filter")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-root", default=None, help="Processed output root")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="Device metadata/future use")
    parser.add_argument("--progress-every", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true", help="Reprocess instead of skipping completed samples")
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)
    training_config = load_config("training", base_dir=args.config_dir)

    overrides: dict[str, object] = {}
    if args.output_root:
        overrides["output_root"] = args.output_root
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.num_workers is not None:
        overrides["num_workers"] = args.num_workers
    if args.seed is not None:
        overrides["seed"] = args.seed
    else:
        overrides["seed"] = int(training_config.get("seed", 42))
    if args.device is not None:
        overrides["device_preference"] = args.device
    if args.progress_every is not None:
        overrides["progress_every"] = args.progress_every
    if args.no_resume:
        overrides["resume"] = False

    settings = PreprocessingSettings.from_pipeline_config(
        pipeline_config, **overrides
    )
    jobs = build_preprocessing_jobs(dataset_config, args.dataset)
    if not jobs:
        print(f"No preprocessing jobs matched: {args.dataset or 'enabled datasets'}")
        return 2

    print(f"Output root: {settings.output_root}")
    print(f"FSE: {settings.fse.to_dict()}")
    print(f"Runtime: batch_size={settings.batch_size}, workers={settings.num_workers}, resume={settings.resume}")
    print(f"Device info: {get_device_info()}")

    summaries: list[dict] = []
    failures = 0
    for job in jobs:
        print(f"\n=== {job['key']} ===")
        try:
            preprocessor = DatasetPreprocessor(
                job["dataset_name"],
                job["config"],
                pipeline_config=pipeline_config,
                dataset_key=job["dataset_key"],
                settings=settings,
            )
        except DatasetNotFoundError as exc:
            print(f"  skipped/unavailable: {exc}")
            continue
        summary = preprocessor.process(
            limit=None if args.limit <= 0 else args.limit,
            split_filter=args.split,
        )
        summaries.append(summary)
        failures += int(summary["failed_this_run"])
        print(
            f"  indexed={summary['indexed_records']} processed_this_run={summary['processed_this_run']} "
            f"skipped={summary['skipped_existing']} failed={summary['failed_this_run']}"
        )
        print(f"  output={summary['output_dir']}")
        print(f"  average={summary['timings']['average_seconds_per_processed_image']} s/image")
        if summary["failures"]:
            print(f"  first failure: {summary['failures'][0]}")

    metadata_payload = {
        "config_fingerprint": settings.fingerprint(),
        "settings": {
            "fse": settings.fse.to_dict(),
            "output_format": settings.output_format,
            "jpeg_quality": settings.jpeg_quality,
            "normalize": settings.normalize,
            "batch_size": settings.batch_size,
            "num_workers": settings.num_workers,
            "seed": settings.seed,
            "resume": settings.resume,
            "output_root": str(settings.output_root),
        },
        "device": get_device_info(),
        "jobs": summaries,
        "totals": {
            "jobs": len(summaries),
            "indexed_records": sum(item["indexed_records"] for item in summaries),
            "processed_this_run": sum(item["processed_this_run"] for item in summaries),
            "skipped_existing": sum(item["skipped_existing"] for item in summaries),
            "failed_this_run": failures,
        },
    }
    metadata_path = settings.output_root / "preprocessing_metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata_payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"\nGlobal metadata: {metadata_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
