#!/usr/bin/env python
"""Generate reproducible, leakage-free train/test split manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetNotFoundError
from src.data.split_generator import SplitError, generate_split
from src.utils.config import load_config, load_dataset_config, resolve_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate leakage-free train/test splits.")
    parser.add_argument("--config-dir", default=None, help="Directory containing YAML configs")
    parser.add_argument("--dataset", action="append", default=None, help="Dataset name (repeatable)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: training.yaml)")
    parser.add_argument("--test-ratio", type=float, default=None, help="Test fraction (default: dataset config)")
    parser.add_argument("--arcade-task", choices=["stenosis", "syntax"], default=None, help="Override ARCADE task")
    parser.add_argument("--out-dir", default=None, help="Split output directory (default: data/splits)")
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    training_config = load_config("training", base_dir=args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)
    seed = args.seed if args.seed is not None else int(training_config.get("seed", 42))
    out_dir = (
        resolve_path(args.out_dir)
        if args.out_dir
        else resolve_path(pipeline_config.get("data", {}).get("splits_dir", "data/splits"))
    )

    datasets = dataset_config.get("datasets", {})
    if args.dataset:
        selected_names = [name for name in datasets if name in set(args.dataset)]
        unknown = sorted(set(args.dataset) - set(datasets))
        if unknown:
            print(f"Unknown dataset(s): {unknown}. Available: {sorted(datasets)}")
            return 2
    else:
        selected_names = [
            name for name, config in datasets.items() if config.get("enabled", True)
        ]

    failures: list[str] = []
    summaries: list[dict] = []
    for name in selected_names:
        config = dict(datasets[name])
        if name == "ARCADE" and args.arcade_task:
            config["task"] = args.arcade_task
        print(f"=== Generating split for {name} (seed={seed}) ===")
        try:
            manifest, paths = generate_split(
                name,
                config,
                seed=seed,
                test_ratio=args.test_ratio,
                out_dir=out_dir,
            )
        except DatasetNotFoundError as exc:
            print(f"  skipped/unavailable: {exc}")
            if args.dataset:
                failures.append(name)
            continue
        except SplitError as exc:
            print(f"  FAILED: {exc}")
            failures.append(name)
            continue

        print(
            f"  samples: {manifest['num_samples']} | groups: {manifest['num_groups']} "
            f"(train {manifest['num_train_groups']}, test {manifest['num_test_groups']})"
        )
        print(
            f"  samples: train {manifest['num_train_samples']}, test {manifest['num_test_samples']} "
            f"| group_by={manifest['group_by']} | test_ratio={manifest['test_ratio']}"
        )
        print(
            f"  integrity: leakage_detected={manifest['integrity']['leakage_detected']}, "
            f"verified={manifest['integrity'].get('verified', True)}"
        )
        for label, path in paths.items():
            print(f"  {label}: {path}")
        summaries.append(
            {
                "dataset": name,
                "num_samples": manifest["num_samples"],
                "num_groups": manifest["num_groups"],
                "num_train_groups": manifest["num_train_groups"],
                "num_test_groups": manifest["num_test_groups"],
                "num_train_samples": manifest["num_train_samples"],
                "num_test_samples": manifest["num_test_samples"],
                "group_by": manifest["group_by"],
                "seed": manifest["seed"],
                "test_ratio": manifest["test_ratio"],
                "files": {key: str(value) for key, value in paths.items()},
            }
        )

    if summaries:
        summary_path = out_dir / "split_summary.json"
        summary_path.write_text(
            json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Split summary: {summary_path}")

    if failures:
        print(f"Failed datasets: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
