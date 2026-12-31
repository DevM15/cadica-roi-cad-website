"""Leakage-free, reproducible train/test split generation."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from src.data.dataset_loader import (
    SUPPORTED_GROUP_BY,
    DatasetNotFoundError,
    Sample,
    create_loader,
)
from src.utils.config import resolve_path

GROUP_BY_PATIENT = "patient"
GROUP_BY_VIDEO = "video"


class SplitError(ValueError):
    """Raised when a valid leakage-free split cannot be produced."""


def split_samples(
    samples: list[Sample],
    group_by: str = "patient",
    test_ratio: float = 0.2,
    seed: int = 42,
    dataset: str = "",
    require_group_ids: bool = True,
) -> dict[str, Any]:
    """Partition samples by patient/video (or explicit image) groups.

    Raises SplitError instead of falling back to frame-level random splitting when
    required group identifiers are missing.
    """
    mode = str(group_by).lower()
    if mode not in SUPPORTED_GROUP_BY:
        raise SplitError(
            f"Unsupported group_by='{group_by}'. Supported: {sorted(SUPPORTED_GROUP_BY)}"
        )
    if not 0.0 < float(test_ratio) < 1.0:
        raise SplitError(f"test_ratio must be between 0 and 1, got {test_ratio}")
    if not samples:
        raise SplitError("No samples available to split")

    sample_ids = [sample.sample_id for sample in samples]
    if len(set(sample_ids)) != len(sample_ids):
        duplicated = sorted({sid for sid in sample_ids if sample_ids.count(sid) > 1})
        raise SplitError(f"Duplicate sample_ids detected: {duplicated[:10]}")

    group_to_samples: dict[str, list[Sample]] = {}
    missing_group_ids: list[str] = []
    for sample in samples:
        group_key = sample.group_key(mode)
        if group_key is None or str(group_key).strip() == "":
            missing_group_ids.append(sample.sample_id)
            continue
        group_to_samples.setdefault(str(group_key), []).append(sample)

    if missing_group_ids:
        raise SplitError(
            f"{len(missing_group_ids)} sample(s) lack group identifier for group_by='{mode}' "
            f"(e.g. {missing_group_ids[:5]}). Refusing to fall back to frame-level splitting."
        )

    groups = sorted(group_to_samples)
    if len(groups) < 2:
        raise SplitError(
            f"Need at least 2 distinct {mode} groups for a train/test split, found {len(groups)}"
        )

    n_test_groups = max(1, min(len(groups) - 1, int(round(len(groups) * float(test_ratio)))))
    rng = random.Random(int(seed))
    shuffled = list(groups)
    rng.shuffle(shuffled)
    test_groups = sorted(shuffled[:n_test_groups])
    train_groups = sorted(shuffled[n_test_groups:])

    train_group_set = set(train_groups)
    test_group_set = set(test_groups)

    split_entries: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for sample in sorted(samples, key=lambda s: s.sample_id):
        group_key = str(sample.group_key(mode))
        split_name = "test" if group_key in test_group_set else "train"
        sample.split = split_name
        split_entries[split_name].append(
            {
                "sample_id": sample.sample_id,
                "group_id": group_key,
                "patient_id": sample.patient_id,
                "video_id": sample.video_id,
                "image_path": sample.image_path,
                "labels": sample.labels,
            }
        )

    group_overlap = sorted(train_group_set & test_group_set)
    train_sample_ids = {entry["sample_id"] for entry in split_entries["train"]}
    test_sample_ids = {entry["sample_id"] for entry in split_entries["test"]}
    sample_overlap = sorted(train_sample_ids & test_sample_ids)

    # Explicit leakage check: no test group may appear in train entries and vice versa.
    train_leaked_groups = sorted(
        {entry["group_id"] for entry in split_entries["train"]} & test_group_set
    )
    test_leaked_groups = sorted(
        {entry["group_id"] for entry in split_entries["test"]} & train_group_set
    )
    leakage_detected = bool(
        group_overlap or sample_overlap or train_leaked_groups or test_leaked_groups
    )
    if leakage_detected:
        raise SplitError("Split integrity check failed: patient/video group leakage detected")

    manifest = {
        "dataset": dataset,
        "seed": int(seed),
        "test_ratio": float(test_ratio),
        "train_ratio": round(1.0 - float(test_ratio), 6),
        "group_by": mode,
        "require_group_ids": bool(require_group_ids),
        "num_samples": len(samples),
        "num_groups": len(groups),
        "num_train_groups": len(train_groups),
        "num_test_groups": len(test_groups),
        "num_train_samples": len(split_entries["train"]),
        "num_test_samples": len(split_entries["test"]),
        "train_groups": train_groups,
        "test_groups": test_groups,
        "splits": split_entries,
        "integrity": {
            "group_overlap": group_overlap,
            "sample_overlap": sample_overlap,
            "train_leaked_groups": train_leaked_groups,
            "test_leaked_groups": test_leaked_groups,
            "leakage_detected": leakage_detected,
        },
    }
    return manifest


def verify_split_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Re-verify a split manifest for disjoint groups and complete coverage."""
    issues: list[str] = []
    splits = manifest.get("splits", {})
    train = splits.get("train", [])
    test = splits.get("test", [])
    train_ids = [entry["sample_id"] for entry in train]
    test_ids = [entry["sample_id"] for entry in test]
    if len(set(train_ids)) != len(train_ids):
        issues.append("Duplicate sample_id in train split")
    if len(set(test_ids)) != len(test_ids):
        issues.append("Duplicate sample_id in test split")
    overlap_ids = sorted(set(train_ids) & set(test_ids))
    if overlap_ids:
        issues.append(f"Sample overlap between train and test: {overlap_ids[:5]}")

    train_groups = {entry["group_id"] for entry in train}
    test_groups = {entry["group_id"] for entry in test}
    group_overlap = sorted(train_groups & test_groups)
    if group_overlap:
        issues.append(f"Group overlap between train and test: {group_overlap[:5]}")

    declared_train_groups = set(manifest.get("train_groups", []))
    declared_test_groups = set(manifest.get("test_groups", []))
    if declared_train_groups & declared_test_groups:
        issues.append("Declared train_groups and test_groups overlap")
    if train_groups != declared_train_groups:
        issues.append("Train entries do not match declared train_groups")
    if test_groups != declared_test_groups:
        issues.append("Test entries do not match declared test_groups")
    if not train:
        issues.append("Train split is empty")
    if not test:
        issues.append("Test split is empty")

    return {
        "valid": not issues,
        "issues": issues,
        "train_samples": len(train),
        "test_samples": len(test),
        "train_groups": len(train_groups),
        "test_groups": len(test_groups),
        "group_overlap": group_overlap,
    }


def _safe_dataset_slug(dataset: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset.strip()) or "dataset"


def write_split_manifest(
    manifest: dict[str, Any], out_dir: Path | str, dataset: str
) -> dict[str, Path]:
    """Persist the combined manifest and isolated train/test files."""
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_dataset_slug(dataset)

    paths = {
        "combined": output_dir / f"{slug}_split.json",
        "train": output_dir / f"{slug}_train.json",
        "test": output_dir / f"{slug}_test.json",
    }
    paths["combined"].write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for split_name in ["train", "test"]:
        payload = {
            "dataset": manifest["dataset"],
            "split": split_name,
            "seed": manifest["seed"],
            "test_ratio": manifest["test_ratio"],
            "train_ratio": manifest["train_ratio"],
            "group_by": manifest["group_by"],
            "groups": manifest[f"{split_name}_groups"],
            "num_samples": manifest[f"num_{split_name}_samples"],
            "samples": manifest["splits"][split_name],
        }
        paths[split_name].write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return paths


def generate_split(
    dataset_name: str,
    dataset_config: dict[str, Any],
    seed: int = 42,
    test_ratio: float | None = None,
    out_dir: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    loader = create_loader(dataset_name, dataset_config)
    if not loader.available:
        raise DatasetNotFoundError(
            f"Dataset '{dataset_name}' is not available at {loader.root}; cannot generate splits."
        )
    samples = loader.load_samples()
    split_config = dataset_config.get("split", {}) or {}
    group_by = split_config.get("group_by")
    if not group_by:
        raise SplitError(
            f"Dataset '{dataset_name}' has no split.group_by configured; refusing to guess a split mode."
        )
    ratio = float(test_ratio if test_ratio is not None else split_config.get("test_ratio", 0.2))
    require_group_ids = bool(split_config.get("require_group_ids", True))

    manifest = split_samples(
        samples,
        group_by=group_by,
        test_ratio=ratio,
        seed=seed,
        dataset=dataset_name,
        require_group_ids=require_group_ids,
    )
    verification = verify_split_manifest(manifest)
    if not verification["valid"]:
        raise SplitError(f"Generated split failed verification: {verification['issues']}")
    manifest["integrity"] = {**manifest["integrity"], "verified": verification["valid"]}
    manifest["loader_issue_count"] = len(loader.issues)

    target_dir = resolve_path(out_dir) if out_dir is not None else resolve_path("data/splits")
    paths = write_split_manifest(manifest, target_dir, dataset_name)
    return manifest, paths
