"""Full coverage audit for screening data.

Compares the original CADICA corpus, the Step 2 processed index, the Step 1
patient split manifest and the samples actually loaded by the training
DataLoader. The audit explains every count difference it finds.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src.data.dataset_loader import create_loader
from src.data.screening_dataset import (
    ScreeningDataConfig,
    build_screening_bundle,
)
from src.preprocessing.pipeline import ImageLoadError, probe_image
from src.utils.config import resolve_path

_CATEGORY_ID_CANONICAL = {
    "p0_20": "p0_20",
    "p20_50": "p20_50",
    "p50_70": "p50_70",
    "p70_90": "p70_90",
    "p90_98": "p90_98",
    "p99": "p99",
    "p100": "p100",
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _valid_image(path: Path | str) -> bool:
    try:
        probe_image(path)
        return True
    except (ImageLoadError, OSError, ValueError):
        return False


def _image_validity(paths: list[Path]) -> tuple[int, int]:
    if len(paths) <= 256:
        valid = sum(1 for path in paths if _valid_image(path))
        return valid, len(paths) - valid
    workers = 16
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_valid_image, paths))
    valid = sum(1 for result in results if result)
    return valid, len(results) - valid


def _split_manifest_stats(manifest_path: Path | None) -> dict[str, Any]:
    if manifest_path is None or not manifest_path.is_file():
        return {"available": False, "path": str(manifest_path) if manifest_path else None}
    payload = _load_json(manifest_path)
    if payload is None:
        return {"available": False, "path": str(manifest_path), "error": "invalid JSON"}
    splits = payload.get("splits", {}) or {}
    return {
        "available": True,
        "path": str(manifest_path),
        "dataset": payload.get("dataset"),
        "seed": payload.get("seed"),
        "test_ratio": payload.get("test_ratio"),
        "group_by": payload.get("group_by"),
        "num_samples": payload.get("num_samples"),
        "num_groups": payload.get("num_groups"),
        "num_train_samples": payload.get("num_train_samples"),
        "num_test_samples": payload.get("num_test_samples"),
        "train_groups": payload.get("train_groups"),
        "test_groups": payload.get("test_groups"),
        "split_entry_counts": {
            name: len(entries) for name, entries in splits.items()
        },
    }


def audit_screening_dataset(
    data_config: ScreeningDataConfig,
    dataset_config: dict[str, Any],
    max_image_validity_scan: int | None = None,
) -> dict[str, Any]:
    """Audit original / processed / manifest / loaded screening counts."""
    issues: list[str] = []
    explanations: list[str] = []

    cadica_entry = (dataset_config.get("datasets", {}) or {}).get("CADICA", {}) or {}
    original_available = False
    original_inventory: dict[str, Any] = {}
    original_samples: list[Any] = []
    original_loader_issues: list[dict[str, Any]] = []
    original_root = None
    try:
        original_loader = create_loader("CADICA", cadica_entry)
        original_available = bool(original_loader.available)
        original_root = getattr(original_loader, "root", None)
        original_inventory = original_loader.inventory() if original_available else {}
        original_samples = original_loader.load_samples() if original_available else []
        original_loader_issues = list(getattr(original_loader, "issues", []))
    except Exception as exc:  # synthetic test configs may omit original CADICA root
        issues.append(f"Original CADICA could not be audited: {exc}")

    original_paths = [Path(sample.image_path) for sample in original_samples]
    valid_original, invalid_original = _image_validity(original_paths) if original_paths else (0, 0)

    original_by_label = Counter(sample.labels.get("video_label") for sample in original_samples)
    original_by_patient = Counter(sample.patient_id for sample in original_samples)
    original_by_video = Counter(sample.video_id for sample in original_samples)
    original_bbox_categories = Counter(
        annotation.category
        for sample in original_samples
        for annotation in sample.annotations
    )
    original_annotated_keyframes = sum(1 for sample in original_samples if sample.annotations)
    original_lesion_bbox_keyframes = sum(
        1 for sample in original_samples if sample.labels.get("video_label") == "lesion"
    )
    unexplained_bbox_category = {
        category: count
        for category, count in original_bbox_categories.items()
        if category not in _CATEGORY_ID_CANONICAL
    }

    processed_payload = _load_json(data_config.processed_index)
    processed_records = list((processed_payload or {}).get("records", []))
    selection = (processed_payload or {}).get("selection", {}) or {}
    if not processed_payload:
        issues.append(f"Processed index is missing or invalid: {data_config.processed_index}")

    processed_by_label: Counter[str] = Counter()
    processed_by_split: Counter[str] = Counter()
    processed_sample_ids: set[str] = set()
    processed_patient_ids: set[str] = set()
    processed_video_ids: set[str] = set()
    for record in processed_records:
        processed_by_label[str((record.get("labels", {}) or {}).get("video_label"))] += 1
        processed_by_split[str(record.get("split"))] += 1
        if record.get("sample_id"):
            processed_sample_ids.add(str(record["sample_id"]))
        if record.get("patient_id"):
            processed_patient_ids.add(str(record["patient_id"]))
        if record.get("video_id"):
            processed_video_ids.add(str(record["video_id"]))

    bundle = build_screening_bundle(data_config)
    manifest_stats = _split_manifest_stats(data_config.split_manifest)

    manifest_payload = _load_json(data_config.split_manifest) if data_config.split_manifest else None
    manifest_samples: dict[str, dict[str, Any]] = {}
    manifest_split_by_sample: dict[str, str] = {}
    if manifest_payload:
        for split_name, entries in (manifest_payload.get("splits", {}) or {}).items():
            for entry in entries or []:
                sample_id = entry.get("sample_id")
                if sample_id:
                    manifest_samples[str(sample_id)] = entry
                    manifest_split_by_sample[str(sample_id)] = split_name

    loaded_ids = {sample.sample_id for sample in bundle.samples}
    processed_ids = {str(record.get("sample_id")) for record in processed_records}
    original_ids = {sample.sample_id for sample in original_samples}

    missing_intersection = sorted(processed_ids - manifest_samples.keys())
    duplicate_sample_ids = [
        sample_id for sample_id, count in Counter(processed_ids).items() if count > 1
    ]
    # processed_ids is a set; compute duplicates from the record list directly.
    seen: set[str] = set()
    repeated: list[str] = []
    for record in processed_records:
        sid = str(record.get("sample_id", ""))
        if sid in seen and sid not in repeated:
            repeated.append(sid)
        seen.add(sid)
    duplicate_sample_ids = repeated

    patient_overlap = {
        "train_val": sorted(
            {s.patient_id for s in bundle.samples if s.split == "train"}
            & {s.patient_id for s in bundle.samples if s.split == "val"}
        ),
        "train_test": sorted(
            {s.patient_id for s in bundle.samples if s.split == "train"}
            & {s.patient_id for s in bundle.samples if s.split == "test"}
        ),
        "val_test": sorted(
            {s.patient_id for s in bundle.samples if s.split == "val"}
            & {s.patient_id for s in bundle.samples if s.split == "test"}
        ),
    }
    video_overlap = {
        "train_val": sorted(
            {s.video_id for s in bundle.samples if s.split == "train" and s.video_id}
            & {s.video_id for s in bundle.samples if s.split == "val" and s.video_id}
        ),
        "train_test": sorted(
            {s.video_id for s in bundle.samples if s.split == "train" and s.video_id}
            & {s.video_id for s in bundle.samples if s.split == "test" and s.video_id}
        ),
        "val_test": sorted(
            {s.video_id for s in bundle.samples if s.split == "val" and s.video_id}
            & {s.video_id for s in bundle.samples if s.split == "test" and s.video_id}
        ),
    }

    image_hashes: dict[str, list[str]] = defaultdict(list)
    hash_error_count = 0
    for sample in bundle.samples:
        path = Path(sample.image_path)
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            digest = hashlib.sha256(path.name.encode("utf-8")).hexdigest()
            hash_error_count += 1
        image_hashes[digest].append(sample.sample_id)
    duplicate_images_across_splits = []
    split_by_sample = {sample.sample_id: sample.split for sample in bundle.samples}
    for digest, sample_ids in image_hashes.items():
        splits = {split_by_sample[sid] for sid in sample_ids}
        if len(splits) > 1:
            duplicate_images_across_splits.append(
                {"hash_prefix": digest[:16], "sample_ids": sorted(sample_ids), "splits": sorted(splits)}
            )

    differences: list[dict[str, Any]] = []

    def add_difference(stage: str, expected: int | None, actual: int, explanation: str) -> None:
        differences.append(
            {
                "stage": stage,
                "expected": expected,
                "actual": actual,
                "delta": (actual - expected) if expected is not None else None,
                "explanation": explanation,
            }
        )

    add_difference(
        "original_selected_keyframes",
        int(original_inventory.get("keyframes_total") or 0) or None,
        len(original_samples),
        "CADICA loader keyframes enumerated from selectedFrames files.",
    )
    add_difference(
        "processed_index_records_vs_original",
        len(original_samples),
        len(processed_records),
        (
            f"Processed index selection requested_limit={selection.get('requested_limit')}, "
            f"mode={selection.get('selection_mode')}, available_samples={selection.get('available_samples')}. "
            "The difference is intentional Step 2 demonstration preprocessing, not a screening loader filter."
            if len(processed_records) != len(original_samples)
            else "Processed index covers all original selected keyframes."
        ),
    )
    add_difference(
        "manifest_samples_vs_original",
        len(original_samples),
        len(manifest_samples),
        "Step 1 CADICA split manifest entries are keyed by sample_id.",
    )
    add_difference(
        "loaded_samples_vs_processed_records",
        len(processed_records),
        len(bundle.samples),
        (
            f"Bundle skipped {len(bundle.skipped)} processed records; reasons are listed in skipped_by_reason."
            if bundle.skipped
            else "Every processed record became a valid screening sample."
        ),
    )

    if not original_available:
        issues.append(f"Original CADICA dataset unavailable at {original_root or cadica_entry.get('root')}")
    if len(processed_records) < len(original_samples):
        issues.append(
            f"Processed screening set is incomplete: {len(processed_records)} processed records vs "
            f"{len(original_samples)} original labeled keyframes. Full training requires complete "
            "Step 2 CADICA preprocessing (--limit 0)."
        )
    if len(bundle.samples) != len(manifest_samples) and manifest_samples:
        # Manifest covers the full original set; loaded samples come only from processed records.
        issues.append(
            f"Loaded screening samples ({len(bundle.samples)}) do not cover the full Step 1 manifest "
            f"({len(manifest_samples)}) because only {len(processed_records)} processed records exist."
        )
    if bundle.skipped:
        issues.append(
            f"{len(bundle.skipped)} processed record(s) were excluded; see skipped_by_reason."
        )
    if any(patient_overlap.values()):
        issues.append(f"Patient overlap detected: {patient_overlap}")
    if any(video_overlap.values()):
        issues.append(f"Video overlap detected: {video_overlap}")
    if duplicate_images_across_splits:
        issues.append(
            f"{len(duplicate_images_across_splits)} duplicate image hash(es) span splits."
        )
    if unexplained_bbox_category:
        issues.append(f"Unexpected CADICA bbox categories: {unexplained_bbox_category}")

    explanations.extend(
        [
            "Original selected keyframes = all frames listed in CADICA *_selectedFrames.txt under selectedVideos.",
            "Processed index records are the subset actually preprocessed by Step 2; the current local index is an evenly-spaced 24-sample demonstration subset.",
            "The screening bundle can only load samples present in the processed index; it cannot invent missing processed images.",
            "The Step 1 split manifest covers all 6126 original keyframes, so loaded-vs-manifest difference equals unprocessed original keyframes plus bundle exclusions.",
        ]
    )

    report = {
        "generated_by": "scripts/audit_screening_dataset.py",
        "source_name": data_config.source_name,
        "original_dataset": {
            "available": original_available,
            "root": str(original_root) if original_root is not None else cadica_entry.get("root"),
            "patients": int(original_inventory.get("patients") or 0),
            "videos_total": int(original_inventory.get("videos_total") or 0),
            "videos_selected": int(original_inventory.get("videos_selected") or 0),
            "images_total": int(original_inventory.get("images_total") or 0),
            "keyframes_total": int(original_inventory.get("keyframes_total") or 0),
            "loader_keyframe_samples": len(original_samples),
            "annotated_keyframes_with_bbox": original_annotated_keyframes,
            "lesion_video_keyframes": original_lesion_bbox_keyframes,
            "nonlesion_video_keyframes": int(original_by_label.get("nonlesion", 0)),
            "valid_images": valid_original,
            "invalid_images": invalid_original,
            "missing_images": sum(
                1 for path in original_paths if not path.is_file()
            ),
            "class_distribution": dict(original_by_label),
            "patients_with_samples": len(original_by_patient),
            "videos_with_samples": len(original_by_video),
            "samples_per_patient": dict(sorted(original_by_patient.items())),
            "samples_per_video": dict(sorted(original_by_video.items())),
            "bbox_categories": dict(original_bbox_categories),
            "loader_issue_count": len(original_loader_issues),
            "loader_issues_sample": original_loader_issues[:10],
        },
        "processed_dataset": {
            "index_path": str(data_config.processed_index),
            "root": str(data_config.processed_root),
            "fingerprint": (processed_payload or {}).get("config_fingerprint"),
            "selection": selection,
            "records": len(processed_records),
            "patients": len(processed_patient_ids),
            "videos": len(processed_video_ids),
            "processed_sample_id_count": len(processed_sample_ids),
            "class_distribution": dict(processed_by_label),
            "split_distribution": dict(processed_by_split),
        },
        "manifest": manifest_stats,
        "loaded_dataset": {
            "valid_samples": len(bundle.samples),
            "patients": bundle.patient_counts,
            "class_distribution": bundle.class_distribution,
            "split_summary": bundle.split_summary,
            "skipped_count": len(bundle.skipped),
            "skipped_by_reason": dict(Counter(item["reason"] for item in bundle.skipped)),
            "skipped": bundle.skipped,
        },
        "label_mapping": {
            "label_field": data_config.label_field,
            "mapping": data_config.label_mapping,
            "classes": data_config.class_names,
            "original_video_labels": dict(original_by_label),
            "processed_video_labels": dict(processed_by_label),
            "loaded_labels": {
                name: sum(
                    values.get(name, 0) for values in bundle.class_distribution.values()
                )
                for name in data_config.class_names
            },
            "verified": data_config.label_mapping == {"nonlesion": 0, "lesion": 1}
            and set(original_by_label) <= {"lesion", "nonlesion"},
            "verification_note": (
                "CADICA lesionVideos.txt lists videos with at least one labelled lesion; "
                "nonlesionVideos.txt lists selected videos with no visible lesions. "
                "Missing/unknown labels are excluded with reason unknown_or_missing_label, "
                "never converted to nonlesion. Bbox severity categories are preserved "
                "separately and do not define the binary screening label."
            ),
            "bbox_categories": dict(original_bbox_categories),
            "unexpected_bbox_categories": unexplained_bbox_category,
        },
        "split_integrity": {
            "patient_overlap": patient_overlap,
            "video_overlap": video_overlap,
            "duplicate_sample_ids_in_processed_index": duplicate_sample_ids,
            "duplicate_image_hashes_across_splits": duplicate_images_across_splits,
            "hash_error_count": hash_error_count,
            "processed_ids_not_in_manifest": missing_intersection[:50],
            "processed_ids_not_in_manifest_count": len(missing_intersection),
            "manifest_samples_not_processed_count": len(set(manifest_samples) - processed_ids),
            "manifest_samples_not_loaded_count": len(set(manifest_samples) - loaded_ids),
        },
        "count_differences": differences,
        "explanations": explanations,
        "issues": issues,
        "valid_for_full_training": len(processed_records) == len(original_samples)
        and len(bundle.samples) == len(manifest_samples)
        and not issues,
        "ready_for_full_training": len(bundle.samples) == len(manifest_samples)
        and manifest_samples != {}
        and not bundle.skipped,
        "recommendation": (
            "Processed set covers the full original labeled set."
            if len(processed_records) == len(original_samples) and not bundle.skipped
            else (
                "Run full Step 2 CADICA preprocessing (--limit 0) before final training; "
                "the current processed subset is a demonstration subset and cannot support "
                "full-dataset training claims."
            )
        ),
    }
    return report
