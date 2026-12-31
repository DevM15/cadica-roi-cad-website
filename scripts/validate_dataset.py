#!/usr/bin/env python
"""Validate configured datasets and write a readable validation report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_validator import render_markdown_report, validate_all_datasets
from src.utils.config import load_config, load_dataset_config, resolve_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate CADICA, ARCADE and CSH datasets.")
    parser.add_argument("--config-dir", default=None, help="Directory containing YAML configs")
    parser.add_argument("--dataset", action="append", default=None, help="Dataset name (repeatable)")
    parser.add_argument(
        "--full-decode",
        action="store_true",
        help="Fully decode every image (slower; detects deeper corruption)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for report files (default: pipeline data.validation_report_dir)",
    )
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)
    full_decode = args.full_decode or bool(
        pipeline_config.get("data", {}).get("full_decode_validation", False)
    )

    reports = validate_all_datasets(dataset_config, full_decode=full_decode, only=args.dataset)
    markdown = render_markdown_report(reports)
    print(markdown)

    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else resolve_path(pipeline_config.get("data", {}).get("validation_report_dir", "outputs/reports"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_validation_report.json"
    md_path = output_dir / "dataset_validation_report.md"
    json_path.write_text(
        json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(markdown, encoding="utf-8")
    print(f"Reports written:\n  {json_path}\n  {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
