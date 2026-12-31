#!/usr/bin/env python
"""Verify processed images, direct source annotations and preserved COCO geometry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import DatasetNotFoundError
from src.preprocessing.dataset_preprocessor import build_preprocessing_jobs
from src.preprocessing.verification import verify_processed_job
from src.utils.config import load_config, load_dataset_config, resolve_path
from src.utils.device import get_device_info


def colab_detected() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def execution_environment() -> dict:
    info = get_device_info()
    return {
        **info,
        "colab_detected": colab_detected(),
        "fse_backend": "cpu-opencv",
        "gpu_operations_used": [],
        "gpu_acceleration_claimed": False,
        "note": (
            "FSE is CPU OpenCV preprocessing. No GPU kernel is used for FSE, so no GPU "
            "acceleration is claimed. GPU detection is reported for Colab/T4 readiness."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify FSE outputs, CADICA bbox files and ARCADE COCO geometry."
    )
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument(
        "--output",
        default="outputs/reports/preprocessing_verification.json",
    )
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)
    output_root = resolve_path(
        args.output_root
        or pipeline_config.get("preprocessing", {}).get("output", {}).get("output_root", "data/processed")
    )
    jobs = build_preprocessing_jobs(dataset_config, args.dataset)
    reports = []
    any_invalid = False

    for job in jobs:
        try:
            report = verify_processed_job(job, pipeline_config, output_root)
        except DatasetNotFoundError as exc:
            print(f"Skipping {job['key']}: {exc}")
            continue
        reports.append(report)
        any_invalid = any_invalid or not report.get("valid", False)
        print(
            f"{job['key']}: records={report.get('records_checked', 0)} "
            f"valid={report.get('valid')} issues={len(report.get('issues', []))}"
        )
        if report.get("dataset") == "CADICA":
            print(
                "  CADICA: "
                f"bbox_files={report.get('bbox_files_checked', 0)} "
                f"bbox_annotations={report.get('bbox_annotations_checked', 0)} "
                f"video_labels={report.get('video_labels_checked', 0)} "
                f"ids={report.get('patient_video_ids_checked', 0)} "
                f"categories={report.get('bbox_category_counts', {})}"
            )
        else:
            print(
                f"  ARCADE {report.get('task')}: "
                f"coco_images={report.get('coco_images_checked', 0)} "
                f"coco_annotations={report.get('coco_annotations_checked', 0)} "
                f"polygons={report.get('coco_polygons_checked', 0)} "
                f"bboxes={report.get('coco_bboxes_checked', 0)} "
                f"categories={report.get('categories_checked', 0)}"
            )
        for issue in report.get("issues", [])[:8]:
            print(f"  - {issue}")

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "valid": not any_invalid,
        "output_root": str(output_root),
        "execution_environment": execution_environment(),
        "jobs": reports,
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"Verification report: {output_path}")
    return 0 if not any_invalid else 1


if __name__ == "__main__":
    raise SystemExit(main())
