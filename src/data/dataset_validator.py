"""Dataset inspection and validation reporting for CADICA, ARCADE and CSH."""

from __future__ import annotations

import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from src.data.dataset_loader import (
    ARCADELoader,
    BaseDatasetLoader,
    CADICALoader,
    create_loader,
)
from src.preprocessing.pipeline import ImageLoadError, probe_image, verify_image_decode


def _scan_one_image(path: Path, full_decode: bool) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    try:
        info = probe_image(path)
        if full_decode:
            verify_image_decode(path)
        return info, None
    except Exception as exc:  # ImageLoadError plus unexpected parser errors
        return None, {"path": str(path), "error": str(exc)}


def _scan_images(image_paths: Iterable[Path], full_decode: bool = False) -> dict[str, Any]:
    paths = list(image_paths)
    dimensions: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    corrupted: list[dict[str, str]] = []
    if len(paths) > 256:
        workers = min(16, max(4, (os.cpu_count() or 4) * 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda p: _scan_one_image(p, full_decode), paths))
    else:
        results = [_scan_one_image(path, full_decode) for path in paths]

    for info, error in results:
        if error is not None:
            corrupted.append(error)
            continue
        assert info is not None
        dimensions[f"{info['width']}x{info['height']}"] += 1
        formats[str(info["format"])] += 1
    return {
        "images_scanned": len(paths),
        "dimensions": dict(dimensions),
        "formats": dict(formats),
        "corrupted_count": len(corrupted),
        "corrupted_samples": corrupted[:20],
        "method": "full_decode" if full_decode else "header_probe",
    }


def _issues_summary(loader: BaseDatasetLoader) -> dict[str, Any]:
    by_kind = Counter(issue["kind"] for issue in loader.issues)
    missing = [issue for issue in loader.issues if issue["kind"] in {"missing_image", "missing_annotation"}]
    return {
        "issues_count": len(loader.issues),
        "by_kind": dict(by_kind),
        "samples": loader.issues[:20],
        "missing_files_count": len(missing),
        "missing_files_samples": missing[:20],
    }


def _base_report(dataset_name: str, root: Path, available: bool) -> dict[str, Any]:
    return {
        "dataset": dataset_name,
        "available": available,
        "root": str(root),
        "images_total": 0,
        "video_sequences": 0,
        "patients": None,
        "image_dimensions": {},
        "image_formats": {},
        "annotation_types": [],
        "vessel_mask_count": 0,
        "lesion_annotation_count": 0,
        "severity_labels": None,
        "missing_annotations": [],
        "corrupted_images": {
            "count": 0,
            "samples": [],
            "method": "not_scanned",
        },
        "missing_files": {"count": 0, "by_kind": {}, "samples": []},
        "class_distribution": {},
        "dataset_specific": {},
        "issues": {"issues_count": 0, "by_kind": {}, "samples": []},
    }


def _unavailable_report(dataset_name: str, root: Path, message: str) -> dict[str, Any]:
    report = _base_report(dataset_name, root, available=False)
    report["missing_annotations"] = ["all annotations (dataset not present)"]
    report["dataset_specific"] = {"note": message}
    report["issues"] = {
        "issues_count": 1,
        "by_kind": {"dataset_unavailable": 1},
        "samples": [{"kind": "dataset_unavailable", "path": str(root), "message": message}],
    }
    return report


def _validate_cadica(dataset_name: str, config: dict[str, Any], full_decode: bool) -> dict[str, Any]:
    loader = create_loader(dataset_name, config)
    assert isinstance(loader, CADICALoader)
    if not loader.available:
        return _unavailable_report(
            dataset_name,
            loader.root,
            f"CADICA not found: expected selectedVideos/ or nonselectedVideos/ under {loader.root}",
        )

    inventory = loader.inventory()
    image_scan = _scan_images(loader.iter_image_files(include_nonselected=True), full_decode)
    annotation_stats = loader.collect_annotation_stats()

    annotation_types = [
        "lesion_bboxes_per_keyframe (.txt: x y w h category)",
        "video_level_lesion_presence (lesionVideos.txt / nonlesionVideos.txt)",
        "keyframe_selection (*_selectedFrames.txt)",
    ]
    if inventory.get("metadata_available"):
        annotation_types.append("clinical_metadata (metadata.xlsx)")

    missing_annotations = [
        "vessel_masks",
        "stenosis_masks",
        "per_lesion_severity_percentage",
        "pixel_level_lesion_masks",
    ]
    if not inventory.get("metadata_available"):
        missing_annotations.append("clinical_metadata")

    issues = _issues_summary(loader)
    report = _base_report(dataset_name, loader.root, available=True)
    report.update(
        {
            "images_total": inventory["images_total"],
            "video_sequences": inventory["videos_total"],
            "patients": inventory["patients"],
            "image_dimensions": image_scan["dimensions"],
            "image_formats": image_scan["formats"],
            "annotation_types": annotation_types,
            "vessel_mask_count": 0,
            "lesion_annotation_count": annotation_stats["boxes_total"],
            "severity_labels": {
                "video_level": inventory["video_label_counts"],
                "per_lesion_percentage": None,
                "note": "CADICA provides video-level lesion/non-lesion labels and bounding boxes; no per-lesion stenosis percentage.",
            },
            "missing_annotations": missing_annotations,
            "corrupted_images": {
                "count": image_scan["corrupted_count"],
                "samples": image_scan["corrupted_samples"],
                "method": image_scan["method"],
                "images_scanned": image_scan["images_scanned"],
            },
            "missing_files": {
                "count": issues["missing_files_count"],
                "by_kind": {
                    kind: count
                    for kind, count in issues["by_kind"].items()
                    if kind in {"missing_image", "missing_annotation"}
                },
                "samples": issues["missing_files_samples"],
            },
            "class_distribution": {
                "videos": inventory["video_label_counts"],
                "keyframes": inventory["keyframes_by_label"],
                "lesion_bboxes_total": annotation_stats["boxes_total"],
                "lesion_bbox_categories": annotation_stats["categories"],
                "groundtruth_files_total": annotation_stats["files_total"],
                "groundtruth_files_with_annotations": annotation_stats["files_with_annotations"],
            },
            "dataset_specific": {
                "patients_total": inventory["patients"],
                "patient_ids": inventory["patient_ids"],
                "videos_selected": inventory["videos_selected"],
                "videos_nonselected": inventory["videos_nonselected"],
                "images_selected": inventory["images_selected"],
                "images_nonselected": inventory["images_nonselected"],
                "keyframes_total": inventory["keyframes_total"],
                "groundtruth_txt_files": inventory["groundtruth_txt_files"],
                "groundtruth_mat_files": inventory["groundtruth_mat_files"],
                "invalid_annotation_lines": annotation_stats["invalid_lines"],
                "metadata": inventory["metadata_summary"],
                "metadata_error": inventory["metadata_error"],
            },
            "issues": {
                "issues_count": issues["issues_count"],
                "by_kind": issues["by_kind"],
                "samples": issues["samples"],
            },
        }
    )
    return report


def _validate_arcade(dataset_name: str, config: dict[str, Any], full_decode: bool) -> dict[str, Any]:
    loader = create_loader(dataset_name, config)
    assert isinstance(loader, ARCADELoader)
    if not loader.available:
        return _unavailable_report(
            dataset_name,
            loader.root / loader.task,
            f"ARCADE task '{loader.task}' not found under {loader.root / loader.task}",
        )

    inventory = loader.inventory()
    image_scan = _scan_images(loader.iter_image_files(), full_decode)

    categories: dict[str, int] = inventory.get("categories", {})
    stenosis_count = int(categories.get("stenosis", 0))
    vessel_region_polygons = sum(
        count for name, count in categories.items() if name.lower() != "stenosis"
    )
    task = inventory["task"]
    annotation_types = [loader.TASK_LABELS[task], "bbox (COCO JSON)"]
    if task == "syntax" and stenosis_count:
        annotation_types.append("stenosis_polygon_segmentation (COCO JSON)")

    split_distribution: dict[str, Any] = {}
    for split, split_info in inventory["splits"].items():
        if not split_info.get("available"):
            split_distribution[split] = {"available": False}
            continue
        images = split_info["images_json"]
        annotated = split_info["images_with_annotations"]
        split_distribution[split] = {
            "available": True,
            "images": images,
            "images_with_annotations": annotated,
            "images_without_annotations": max(images - annotated, 0),
            "annotations": split_info["annotations"],
            "categories": split_info["categories"],
        }

    issues = _issues_summary(loader)
    report = _base_report(dataset_name, loader.root, available=True)
    report.update(
        {
            "images_total": inventory["images_total"],
            "video_sequences": 0,
            "patients": None,
            "image_dimensions": image_scan["dimensions"] or inventory["dimensions_from_json"],
            "image_formats": image_scan["formats"],
            "annotation_types": annotation_types,
            "vessel_mask_count": 0,
            "lesion_annotation_count": stenosis_count,
            "severity_labels": {
                "available": False,
                "note": "ARCADE annotates stenosis regions; it does not provide numeric stenosis degree/severity grades.",
            },
            "missing_annotations": [
                "patient_identifiers",
                "video_sequence_identifiers",
                "numeric_severity_labels",
                "precomputed_pixel_mask_files",
            ],
            "corrupted_images": {
                "count": image_scan["corrupted_count"],
                "samples": image_scan["corrupted_samples"],
                "method": image_scan["method"],
                "images_scanned": image_scan["images_scanned"],
            },
            "missing_files": {
                "count": issues["missing_files_count"],
                "by_kind": {
                    kind: count
                    for kind, count in issues["by_kind"].items()
                    if kind in {"missing_image", "missing_annotation"}
                },
                "samples": issues["missing_files_samples"],
            },
            "class_distribution": {
                "by_split": split_distribution,
                "image_level_stenosis": {
                    "with_stenosis_annotation": sum(
                        split["images_with_annotations"]
                        for split in split_distribution.values()
                        if split.get("available") and task == "stenosis"
                    )
                    if task == "stenosis"
                    else None,
                    "note": "Presence of a category-26 stenosis polygon; no stenosis-degree grading.",
                },
            },
            "dataset_specific": {
                "task": task,
                "tasks_available": config.get("tasks_available", ["stenosis", "syntax"]),
                "annotation_format": "COCO JSON (images, annotations, categories)",
                "category_counts": categories,
                "vessel_region_polygon_annotations": vessel_region_polygons,
                "mask_representation": "COCO polygon segmentation (rasterizable; no mask PNG files present)",
                "patient_identifiers_available": False,
                "splits": inventory["splits"],
            },
            "issues": {
                "issues_count": issues["issues_count"],
                "by_kind": issues["by_kind"],
                "samples": issues["samples"],
            },
        }
    )
    return report


def _validate_csh(dataset_name: str, config: dict[str, Any], full_decode: bool) -> dict[str, Any]:
    loader = create_loader(dataset_name, config)
    if not loader.available:
        return _unavailable_report(
            dataset_name,
            loader.root,
            f"CSH dataset not present at {loader.root}. Acquire the dataset and set CSH_ROOT "
            "or configs/dataset.yaml before validation.",
        )
    inventory = loader.inventory()
    image_scan = _scan_images(loader.iter_image_files(), full_decode)
    issues = _issues_summary(loader)
    report = _base_report(dataset_name, loader.root, available=True)
    report.update(
        {
            "images_total": inventory["images_total"],
            "video_sequences": inventory.get("videos_total", 0),
            "patients": inventory.get("patients"),
            "image_dimensions": image_scan["dimensions"],
            "image_formats": image_scan["formats"],
            "annotation_types": ["mask_file (generic discovery by filename stem)"]
            if inventory.get("annotation_files")
            else [],
            "vessel_mask_count": inventory.get("annotation_files", 0),
            "lesion_annotation_count": 0,
            "severity_labels": {"available": False, "note": "CSH layout not locally inspected."},
            "missing_annotations": ["verified dataset-specific schema"],
            "corrupted_images": {
                "count": image_scan["corrupted_count"],
                "samples": image_scan["corrupted_samples"],
                "method": image_scan["method"],
            },
            "missing_files": {
                "count": issues["missing_files_count"],
                "by_kind": issues["by_kind"],
                "samples": issues["missing_files_samples"],
            },
            "del": None,
            "issues": {
                "issues_count": issues["issues_count"],
                "by_kind": issues["by_kind"],
                "samples": issues["samples"],
            },
        }
    )
    report.pop("del", None)
    return report


def validate_dataset(
    dataset_name: str,
    config: dict[str, Any],
    full_decode: bool = False,
) -> dict[str, Any]:
    loader_type = str(config.get("type", dataset_name)).lower()
    if loader_type == "cadica":
        return _validate_cadica(dataset_name, config, full_decode)
    if loader_type == "arcade":
        return _validate_arcade(dataset_name, config, full_decode)
    if loader_type == "csh":
        return _validate_csh(dataset_name, config, full_decode)
    return _unavailable_report(dataset_name, Path(str(config.get("root", ""))), "Unknown dataset type")


def validate_all_datasets(
    dataset_config: dict[str, Any],
    full_decode: bool = False,
    only: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for name, config in dataset_config.get("datasets", {}).items():
        if only and name not in only:
            continue
        reports[name] = validate_dataset(name, config, full_decode=full_decode)
    return reports


def render_markdown_report(reports: dict[str, dict[str, Any]]) -> str:
    lines: list[str] = ["# Dataset Validation Report", ""]
    for name, report in reports.items():
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"- **Available:** {report['available']}")
        lines.append(f"- **Root:** `{report['root']}`")
        if not report["available"]:
            note = report.get("dataset_specific", {}).get("note")
            if note:
                lines.append(f"- **Note:** {note}")
            lines.append("")
            continue
        lines.append(f"- **Images total:** {report['images_total']}")
        lines.append(f"- **Video sequences:** {report['video_sequences']}")
        lines.append(f"- **Patients:** {report['patients']}")
        lines.append(f"- **Image dimensions:** {report['image_dimensions']}")
        lines.append(f"- **Image formats:** {report['image_formats']}")
        lines.append(f"- **Annotation types:** {report['annotation_types']}")
        lines.append(f"- **Vessel masks:** {report['vessel_mask_count']}")
        lines.append(f"- **Lesion annotations:** {report['lesion_annotation_count']}")
        lines.append(f"- **Severity labels:** {report['severity_labels']}")
        lines.append(f"- **Missing annotation types:** {report['missing_annotations']}")
        corrupted = report["corrupted_images"]
        lines.append(
            f"- **Corrupted images:** {corrupted['count']} "
            f"(method: {corrupted.get('method')}, scanned: {corrupted.get('images_scanned', 0)})"
        )
        for sample in corrupted.get("samples", [])[:5]:
            lines.append(f"  - `{sample['path']}` — {sample['error']}")
        missing = report["missing_files"]
        lines.append(f"- **Missing files:** {missing['count']}")
        lines.append(f"- **Class distribution:**")
        for key, value in report["class_distribution"].items():
            lines.append(f"  - {key}: {value}")
        lines.append("- **Dataset-specific metadata:**")
        for key, value in report["dataset_specific"].items():
            lines.append(f"  - {key}: {value}")
        issues = report["issues"]
        lines.append(f"- **Loader issues:** {issues['issues_count']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
