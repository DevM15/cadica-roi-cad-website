#!/usr/bin/env python
"""Audit original vs processed vs split-manifest vs loaded screening samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.screening_audit import audit_screening_dataset
from src.data.screening_dataset import ScreeningDataConfig
from src.utils.config import load_config, load_dataset_config, resolve_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit CADICA screening dataset coverage.")
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--source", default="CADICA")
    parser.add_argument(
        "--output",
        default="outputs/screening/reports/screening_dataset_audit.json",
    )
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    model_config = load_config("model", base_dir=args.config_dir)
    training_config = load_config("training", base_dir=args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)

    data_config = ScreeningDataConfig.from_configs(
        dataset_config,
        model_config,
        training_config,
        pipeline_config=pipeline_config,
        source_name=args.source,
    )
    report = audit_screening_dataset(data_config, dataset_config)

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    original = report["original_dataset"]
    processed = report["processed_dataset"]
    loaded = report["loaded_dataset"]
    print(f"Original CADICA keyframes: {original['keyframes_total']} "
          f"(patients={original['patients']}, videos={original['videos_selected']})")
    print(f"Processed index records: {processed['records']} patients={processed['patients']}")
    print(f"Loaded screening samples: {loaded['valid_samples']} skipped={loaded['skipped_count']}")
    print(f"Class distribution (loaded): {loaded['class_distribution']}")
    print(f"Split integrity: {json.dumps(report['split_integrity']['patient_overlap'])}")
    print(f"Ready for full training: {report['ready_for_full_training']}")
    print("Issues:")
    for issue in report["issues"]:
        print(f"  - {issue}")
    print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
