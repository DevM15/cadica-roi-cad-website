#!/usr/bin/env python
"""Inspect configured datasets and print structural inventory summaries."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetError, create_loader
from src.utils.config import load_dataset_config


def inspect(dataset_config: dict, only: list[str] | None = None) -> dict:
    results: dict[str, dict] = {}
    for name, config in dataset_config.get("datasets", {}).items():
        if only and name not in only:
            continue
        try:
            loader = create_loader(name, config)
        except DatasetError as exc:
            results[name] = {"dataset": name, "available": False, "error": str(exc)}
            continue
        if not loader.available:
            results[name] = {
                "dataset": name,
                "available": False,
                "root": str(loader.root),
                "note": "Dataset path not found or required structure missing.",
            }
            continue
        inventory = loader.inventory()
        inventory["available"] = True
        inventory["loader_issue_count"] = len(loader.issues)
        results[name] = inventory
    return results


def print_summary(results: dict[str, dict]) -> None:
    for name, info in results.items():
        print(f"=== {name} ===")
        if not info.get("available", False):
            print(f"  unavailable: {info.get('note') or info.get('error')}")
            print(f"  root: {info.get('root', 'n/a')}")
            continue
        print(f"  root: {info.get('root')}")
        if info.get("task"):
            print(f"  task: {info['task']}")
        print(f"  images: {info.get('images_total', 0)}")
        print(f"  videos: {info.get('videos_total', info.get('video_sequences', 0))}")
        print(f"  patients: {info.get('patients')}")
        for key in [
            "videos_selected",
            "videos_nonselected",
            "images_selected",
            "images_nonselected",
            "keyframes_total",
            "groundtruth_txt_files",
            "groundtruth_mat_files",
            "video_label_counts",
            "annotations_total",
            "categories",
            "metadata_available",
            "annotation_files",
        ]:
            if key in info:
                print(f"  {key}: {info[key]}")
        print(f"  loader issues: {info.get('loader_issue_count', 0)}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect CADICA, ARCADE and CSH dataset structures.")
    parser.add_argument("--config-dir", default=None, help="Directory containing dataset.yaml")
    parser.add_argument("--dataset", action="append", default=None, help="Dataset name (repeatable)")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    parser.add_argument("--output", default=None, help="Optional path to write JSON summary")
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    results = inspect(dataset_config, only=args.dataset)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print_summary(results)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Saved JSON report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
