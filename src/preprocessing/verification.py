"""Integrity verification for FSE-processed datasets.

CADICA checks go back to the original groundtruth .txt files, lesion/non-lesion
video lists, and directory-derived patient/video IDs. ARCADE checks compare the
processed COCO outputs against the original COCO JSON, including polygons,
bounding boxes, image IDs and category definitions.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from src.data.dataset_loader import DatasetNotFoundError, create_loader
from src.preprocessing.pipeline import ImageLoadError, load_image, probe_image


def _read_video_list(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    values: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if line:
            values.add(Path(line.split()[0]).stem)
    return values


def _derive_cadica_identity(image_path: Path) -> dict[str, str] | None:
    parts = image_path.parts
    for source_folder in ("selectedVideos", "nonselectedVideos"):
        if source_folder in parts:
            index = parts.index(source_folder)
            if len(parts) <= index + 3:
                return None
            return {
                "patient_id": parts[index + 1],
                "original_video_id": parts[index + 2],
                "video_id": f"{parts[index + 1]}/{parts[index + 2]}",
                "frame_id": image_path.stem,
                "source_folder": source_folder,
            }
    return None


def parse_cadica_bbox_file(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse a CADICA groundtruth file directly, independent of the loader."""
    annotations: list[dict[str, Any]] = []
    issues: list[str] = []
    if not path.is_file():
        return annotations, [f"missing bbox file: {path}"]
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            issues.append(f"{path}:{line_number}: malformed line {line!r}")
            continue
        try:
            x, y, width, height = (float(value) for value in parts[:4])
        except ValueError:
            issues.append(f"{path}:{line_number}: non-numeric bbox {line!r}")
            continue
        if width <= 0 or height <= 0:
            issues.append(f"{path}:{line_number}: non-positive bbox size")
            continue
        annotations.append(
            {
                "kind": "bbox",
                "category": " ".join(parts[4:]),
                "bbox": [x, y, width, height],
                "segmentation": None,
                "area": None,
                "attributes": {},
            }
        )
    return annotations, issues


def _verify_processed_images(records: Iterable[dict[str, Any]], output_root: Path) -> dict[str, Any]:
    issues: list[str] = []
    missing_output = 0
    corrupted_output = 0
    dimension_mismatch = 0
    checked = 0
    for record in records:
        sample_id = record.get("sample_id")
        processed_path = output_root / record["processed_relpath"]
        if not processed_path.is_file():
            missing_output += 1
            issues.append(f"missing processed image: {processed_path}")
            continue
        try:
            info = probe_image(processed_path)
            load_image(processed_path)
        except ImageLoadError as exc:
            corrupted_output += 1
            issues.append(f"corrupted processed image: {processed_path}: {exc}")
            continue
        checked += 1
        expected_width = record["processed_image"]["width"]
        expected_height = record["processed_image"]["height"]
        original_width = record["original_image"]["width"]
        original_height = record["original_image"]["height"]
        if (info["width"], info["height"]) != (expected_width, expected_height):
            dimension_mismatch += 1
            issues.append(
                f"processed dimension mismatch: {sample_id} file={info['width']}x{info['height']} "
                f"record={expected_width}x{expected_height}"
            )
        if (expected_width, expected_height) != (original_width, original_height):
            dimension_mismatch += 1
            issues.append(f"initial FSE changed dimensions: {sample_id}")
        source_path = record.get("source_image_path")
        if source_path:
            try:
                source_info = probe_image(source_path)
            except ImageLoadError as exc:
                issues.append(f"source image unreadable: {source_path}: {exc}")
                continue
            if (source_info["width"], source_info["height"]) != (original_width, original_height):
                dimension_mismatch += 1
                issues.append(f"source image dimensions differ from record: {sample_id}")

    return {
        "processed_images_checked": checked,
        "missing_processed_images": missing_output,
        "corrupted_processed_images": corrupted_output,
        "dimension_mismatches": dimension_mismatch,
        "issues": issues,
    }


def verify_cadica_records(
    records: list[dict[str, Any]],
    output_root: Path,
) -> dict[str, Any]:
    """Directly verify CADICA bbox files, severity labels and patient/video IDs."""
    issues: list[str] = []
    bbox_files_checked = 0
    bbox_annotations_checked = 0
    video_labels_checked = 0
    patient_video_ids_checked = 0
    severity_label_counts: Counter[str] = Counter()
    bbox_category_counts: Counter[str] = Counter()
    annotation_mismatches = 0
    identity_mismatches = 0
    label_mismatches = 0

    for record in records:
        sample_id = record.get("sample_id")
        source_path_value = record.get("source_image_path")
        if not source_path_value:
            issues.append(f"record has no source image path: {sample_id}")
            continue
        source_path = Path(source_path_value)
        source_issues: list[str] = []
        if not source_path.is_file():
            source_issues.append(f"source image missing: {source_path}")

        identity = _derive_cadica_identity(source_path)
        if identity is None:
            identity_mismatches += 1
            issues.append(f"cannot derive CADICA patient/video identity: {sample_id}")
            continue

        if (
            record.get("patient_id") != identity["patient_id"]
            or record.get("video_id") != identity["video_id"]
            or record.get("frame_id") != identity["frame_id"]
        ):
            identity_mismatches += 1
            issues.append(
                f"CADICA patient/video/frame mismatch: {sample_id} "
                f"expected {identity['patient_id']}/{identity['video_id']}/{identity['frame_id']}"
            )
        else:
            patient_video_ids_checked += 1

        extra = record.get("extra", {}) or {}
        if extra:
            if (
                extra.get("original_patient_id") not in {None, identity["patient_id"]}
                or extra.get("original_video_id") not in {None, identity["original_video_id"]}
            ):
                identity_mismatches += 1
                issues.append(f"CADICA extra patient/video IDs mismatch: {sample_id}")

        source_folder = identity["source_folder"]
        labels = record.get("labels", {}) or {}
        actual_label = labels.get("video_label")
        if source_folder == "selectedVideos":
            video_dir = source_path.parent.parent
            patient_dir = video_dir.parent
            lesion_set = _read_video_list(patient_dir / "lesionVideos.txt")
            nonlesion_set = _read_video_list(patient_dir / "nonlesionVideos.txt")
            video_name = video_dir.name
            in_lesion = video_name in lesion_set
            in_nonlesion = video_name in nonlesion_set
            if in_lesion and in_nonlesion:
                expected_label = "conflict"
            elif in_lesion:
                expected_label = "lesion"
            elif in_nonlesion:
                expected_label = "nonlesion"
            else:
                expected_label = "unknown"
            video_labels_checked += 1
            severity_label_counts[expected_label] += 1
            if actual_label != expected_label:
                label_mismatches += 1
                issues.append(
                    f"CADICA severity/video label mismatch: {sample_id} "
                    f"expected={expected_label} actual={actual_label}"
                )

            bbox_path = video_dir / "groundtruth" / f"{identity['frame_id']}.txt"
            if bbox_path.is_file():
                expected_annotations, parse_issues = parse_cadica_bbox_file(bbox_path)
                bbox_files_checked += 1
                bbox_annotations_checked += len(expected_annotations)
                for annotation in expected_annotations:
                    bbox_category_counts[str(annotation["category"])] += 1
                issues.extend(parse_issues)
                actual_annotations = record.get("annotations", [])
                if actual_annotations != expected_annotations:
                    annotation_mismatches += 1
                    issues.append(
                        f"CADICA bbox annotation mismatch: {sample_id} "
                        f"file={len(expected_annotations)} index={len(actual_annotations)}"
                    )
                if labels.get("lesion_annotation_count") != len(expected_annotations):
                    label_mismatches += 1
                    issues.append(f"CADICA lesion_annotation_count mismatch: {sample_id}")
                if bool(labels.get("has_lesion_annotations")) != (len(expected_annotations) > 0):
                    label_mismatches += 1
                    issues.append(f"CADICA has_lesion_annotations mismatch: {sample_id}")
            else:
                actual_annotations = record.get("annotations", [])
                if expected_label == "lesion":
                    issues.append(f"CADICA lesion keyframe has no bbox file: {sample_id} ({bbox_path})")
                if actual_annotations:
                    annotation_mismatches += 1
                    issues.append(f"CADICA annotations exist without bbox file: {sample_id}")
        else:
            # Nonselected CADICA videos have no lesion annotation files.
            if actual_label != "nonselected":
                label_mismatches += 1
                issues.append(f"CADICA nonselected label mismatch: {sample_id}")
            if record.get("annotations"):
                annotation_mismatches += 1
                issues.append(f"CADICA nonselected record has unexpected annotations: {sample_id}")

        issues.extend(source_issues)

    return {
        "bbox_files_checked": bbox_files_checked,
        "bbox_annotations_checked": bbox_annotations_checked,
        "video_labels_checked": video_labels_checked,
        "patient_video_ids_checked": patient_video_ids_checked,
        "severity_label_counts": dict(severity_label_counts),
        "bbox_category_counts": dict(bbox_category_counts),
        "annotation_mismatches": annotation_mismatches,
        "label_mismatches": label_mismatches,
        "identity_mismatches": identity_mismatches,
        "issues": issues,
    }


def verify_arcade_records(
    records: list[dict[str, Any]],
    output_dir: Path,
    output_root: Path,
    task: str,
) -> dict[str, Any]:
    """Verify processed COCO images, polygons, bboxes and categories against source JSON."""
    issues: list[str] = []
    annotation_files_checked = 0
    coco_images_checked = 0
    coco_annotations_checked = 0
    coco_polygons_checked = 0
    coco_bboxes_checked = 0
    categories_checked = 0
    category_counts: Counter[str] = Counter()
    missing_annotation_files: list[str] = []
    records_by_source: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        source = record.get("source_annotation_path")
        if source:
            records_by_source.setdefault(str(source), []).append(record)

    for source_path, source_records in sorted(records_by_source.items()):
        source = Path(source_path)
        if not source.is_file():
            issues.append(f"source COCO JSON missing: {source}")
            continue
        original = json.loads(source.read_text(encoding="utf-8"))
        split_name = source.stem
        processed_path = output_dir / "annotations" / f"{split_name}.json"
        if not processed_path.is_file():
            missing_annotation_files.append(str(processed_path))
            issues.append(f"processed COCO JSON missing: {processed_path}")
            continue
        annotation_files_checked += 1
        payload = json.loads(processed_path.read_text(encoding="utf-8"))

        original_categories = original.get("categories", [])
        processed_categories = payload.get("categories", [])
        if processed_categories != original_categories:
            issues.append(f"ARCADE {task} categories changed: {processed_path}")
        categories_checked += len(original_categories)
        original_category_names = {
            int(category["id"]): str(category.get("name", category["id"]))
            for category in original_categories
            if "id" in category
        }
        original_category_ids = set(original_category_names)

        expected_image_ids = {
            int(record.get("extra", {}).get("image_id", record.get("frame_id")))
            for record in source_records
            if record.get("extra", {}).get("image_id", record.get("frame_id")) is not None
        }
        processed_image_ids = {int(image["id"]) for image in payload.get("images", [])}
        if processed_image_ids != expected_image_ids:
            issues.append(
                f"ARCADE {task} processed image IDs mismatch in {processed_path}: "
                f"expected={sorted(expected_image_ids)} actual={sorted(processed_image_ids)}"
            )

        original_images = {int(image["id"]): image for image in original.get("images", [])}
        # ARCADE train JSONs contain duplicate annotation IDs, so preserve ordered lists
        # instead of keying annotations by ID.
        expected_annotations = [
            annotation
            for annotation in original.get("annotations", [])
            if int(annotation.get("image_id", -1)) in processed_image_ids
        ]
        processed_annotations = list(payload.get("annotations", []))
        if len(processed_annotations) != len(expected_annotations):
            issues.append(
                f"ARCADE {task} annotation count mismatch in {processed_path}: "
                f"expected={len(expected_annotations)} actual={len(processed_annotations)}"
            )

        for image_id in sorted(processed_image_ids):
            image = next(
                (item for item in payload.get("images", []) if int(item["id"]) == image_id),
                None,
            )
            if image is None:
                continue
            coco_images_checked += 1
            original_image = original_images.get(image_id)
            if original_image is None:
                issues.append(f"ARCADE {task} processed image not in source: {image_id}")
                continue
            if image.get("width") != original_image.get("width") or image.get("height") != original_image.get("height"):
                issues.append(f"ARCADE {task} image dimensions changed: {image_id}")
            if image.get("source_file_name") != original_image.get("file_name"):
                issues.append(f"ARCADE {task} source_file_name not preserved: {image_id}")
            if not (output_dir / image.get("file_name", "")).is_file():
                issues.append(f"ARCADE {task} processed image file missing: {image_id}")

        for position, (expected, actual) in enumerate(
            zip(expected_annotations, processed_annotations)
        ):
            for field in ("id", "image_id", "category_id", "bbox", "segmentation", "area"):
                if field in expected and actual.get(field) != expected.get(field):
                    issues.append(
                        f"ARCADE {task} annotation position {position} "
                        f"(id={expected.get('id')}) field '{field}' changed"
                    )
            category_id = int(actual.get("category_id"))
            category_name = original_category_names.get(category_id, str(category_id))
            category_counts[category_name] += 1
            if category_id not in original_category_ids:
                issues.append(
                    f"ARCADE {task} unknown category_id {category_id} "
                    f"at annotation position {position}"
                )
            segmentation = actual.get("segmentation")
            if isinstance(segmentation, list) and segmentation:
                coco_polygons_checked += 1
                if not isinstance(segmentation[0], list) or len(segmentation[0]) < 6:
                    issues.append(
                        f"ARCADE {task} invalid polygon at annotation position {position}"
                    )
            bbox = actual.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                coco_bboxes_checked += 1
            else:
                issues.append(
                    f"ARCADE {task} missing/invalid bbox at annotation position {position}"
                )
            coco_annotations_checked += 1

        if task == "stenosis":
            if any(int(annotation.get("category_id", -1)) != 26 for annotation in processed_annotations):
                issues.append(f"ARCADE stenosis unexpected non-stenosis category in {processed_path}")
        elif task == "syntax":
            if any(int(annotation.get("category_id", -1)) not in original_category_ids for annotation in processed_annotations):
                issues.append(f"ARCADE syntax category outside source definitions in {processed_path}")

    return {
        "annotation_files_checked": annotation_files_checked,
        "coco_images_checked": coco_images_checked,
        "coco_annotations_checked": coco_annotations_checked,
        "coco_polygons_checked": coco_polygons_checked,
        "coco_bboxes_checked": coco_bboxes_checked,
        "categories_checked": categories_checked,
        "category_counts": dict(category_counts),
        "missing_annotation_files": missing_annotation_files,
        "issues": issues,
    }


def verify_processed_job(
    job: dict[str, Any],
    pipeline_config: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    """Run all integrity checks for one CADICA / ARCADE task."""
    loader = create_loader(job["dataset_name"], job["config"])
    if not loader.available:
        return {
            "dataset_key": job["key"],
            "available": False,
            "valid": False,
            "issues": [f"dataset unavailable at {loader.root}"],
        }
    samples = {sample.sample_id: sample for sample in loader.load_samples()}
    output_dir = output_root / Path(job["dataset_key"])
    index_path = output_dir / "metadata" / "preprocessing_index.json"
    if not index_path.is_file():
        return {
            "dataset_key": job["key"],
            "available": True,
            "valid": False,
            "issues": [f"missing index: {index_path}"],
        }
    index = json.loads(index_path.read_text(encoding="utf-8"))
    records = index.get("records", [])

    issues: list[str] = []
    missing_source = 0
    annotation_mismatches = 0
    label_mismatches = 0
    identity_mismatches = 0
    records_checked = 0

    for record in records:
        sample_id = record.get("sample_id")
        sample = samples.get(sample_id)
        if sample is None:
            missing_source += 1
            issues.append(f"processed record has no source sample: {sample_id}")
            continue
        records_checked += 1
        if (
            record.get("patient_id") != sample.patient_id
            or record.get("video_id") != sample.video_id
            or record.get("frame_id") != sample.frame_id
        ):
            identity_mismatches += 1
            issues.append(f"patient/video/frame identity mismatch: {sample_id}")
        if record.get("labels") != sample.labels:
            label_mismatches += 1
            issues.append(f"label mismatch: {sample_id}")
        if record.get("annotations") != [annotation.to_dict() for annotation in sample.annotations]:
            annotation_mismatches += 1
            issues.append(f"annotation mismatch vs loader: {sample_id}")

    image_checks = _verify_processed_images(records, output_root)
    issues.extend(image_checks["issues"])

    if job["task"]:
        task_checks = verify_arcade_records(records, output_dir, output_root, job["task"])
        annotation_mismatches += len([issue for issue in task_checks["issues"] if "annotation" in issue])
    else:
        task_checks = verify_cadica_records(records, output_root)
        annotation_mismatches += task_checks["annotation_mismatches"]
        label_mismatches += task_checks["label_mismatches"]
        identity_mismatches += task_checks["identity_mismatches"]
    issues.extend(task_checks["issues"])

    report = {
        "dataset_key": job["key"],
        "available": True,
        "dataset": job["dataset_name"],
        "task": job["task"],
        "output_dir": str(output_dir),
        "records_checked": records_checked,
        "source_samples": len(samples),
        "missing_source_records": missing_source,
        "annotation_mismatches": annotation_mismatches,
        "label_mismatches": label_mismatches,
        "identity_mismatches": identity_mismatches,
        **image_checks,
        **task_checks,
        "issues": issues,
        "valid": not issues,
    }
    return report
