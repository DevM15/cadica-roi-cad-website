"""Resumable FSE preprocessing for CADICA and ARCADE (stenosis/syntax).

The original datasets are read-only. Processed images, indexes and updated COCO
annotation files are written under a separate output root.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.dataset_loader import DatasetNotFoundError, Sample, create_loader
from src.evaluation.preprocessing_metrics import aggregate_metrics, compare_preprocessing
from src.preprocessing.annotations import scale_annotations, scale_coco_annotation
from src.preprocessing.fse import FSEConfig, FSEPreprocessor
from src.utils.config import resolve_path
from src.utils.device import dataloader_pin_memory, get_device_info, resolve_device

OUTPUT_FORMATS = {"png": "png", "jpg": "jpg", "jpeg": "jpg", "bmp": "bmp", "tif": "tif", "tiff": "tif"}


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)) or "unknown"


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "dataset"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n")


def _atomic_save_image(image: np.ndarray, path: Path, settings: "PreprocessingSettings") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp" + path.suffix)
    params: list[int] = []
    if settings.output_format == "jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, int(settings.jpeg_quality)]
    success = cv2.imwrite(str(temporary), image, params)
    if not success or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise IOError(f"Failed to write processed image: {path}")
    os.replace(temporary, path)


def load_split_lookup(splits_dir: Path | str, dataset_name: str) -> dict[str, str]:
    path = resolve_path(splits_dir) / f"{dataset_name}_split.json"
    if not path.is_file():
        return {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    lookup: dict[str, str] = {}
    for split_name in ("train", "test"):
        for entry in manifest.get("splits", {}).get(split_name, []):
            sample_id = entry.get("sample_id")
            if sample_id:
                lookup[str(sample_id)] = split_name
    return lookup


@dataclass
class PreprocessingSettings:
    fse: FSEConfig = field(default_factory=FSEConfig)
    output_format: str = "png"
    jpeg_quality: int = 95
    normalize: str = "none"
    batch_size: int = 8
    num_workers: int = 4
    seed: int = 42
    resume: bool = True
    progress_every: int = 25
    pin_memory: bool = True
    output_root: Path = field(default_factory=lambda: resolve_path("data/processed"))
    device_preference: str = "auto"

    def __post_init__(self) -> None:
        output_format = str(self.output_format).lower().lstrip(".")
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"Unsupported output format '{self.output_format}'. Use {sorted(OUTPUT_FORMATS)}")
        self.output_format = OUTPUT_FORMATS[output_format]
        self.jpeg_quality = int(max(1, min(100, int(self.jpeg_quality))))
        self.batch_size = int(max(1, int(self.batch_size)))
        self.num_workers = int(max(0, int(self.num_workers)))
        self.progress_every = int(max(1, int(self.progress_every)))
        self.normalize = str(self.normalize).lower()
        if self.normalize not in {"none", "minmax"}:
            raise ValueError("normalize must be 'none' or 'minmax'")
        self.output_root = resolve_path(self.output_root)
        if self.fse.normalize != self.normalize:
            self.fse.normalize = self.normalize

    @classmethod
    def from_pipeline_config(
        cls,
        pipeline_config: dict[str, Any] | None,
        output_root: Path | str | None = None,
        **overrides: Any,
    ) -> "PreprocessingSettings":
        pipeline_config = pipeline_config or {}
        preprocessing = pipeline_config.get("preprocessing", {}) or {}
        fse_block = preprocessing.get("fse", {}) or {}
        output_block = preprocessing.get("output", {}) or {}
        runtime = preprocessing.get("runtime", {}) or {}
        drive = preprocessing.get("google_drive", {}) or {}

        normalize = output_block.get("normalize", "none")
        if isinstance(normalize, bool):
            normalize = "minmax" if normalize else "none"
        format_value = output_block.get("format", "png")

        configured_root = output_root
        if configured_root is None:
            if drive.get("enabled") and drive.get("root"):
                configured_root = Path(drive["root"]) / drive.get("processed_dir", "processed")
            else:
                configured_root = output_block.get(
                    "output_root", pipeline_config.get("data", {}).get("processed_dir", "data/processed")
                )

        values: dict[str, Any] = {
            "fse": FSEConfig.from_mapping(fse_block, normalize=normalize),
            "output_format": format_value,
            "jpeg_quality": output_block.get("jpeg_quality", 95),
            "normalize": normalize,
            "batch_size": runtime.get("batch_size", 8),
            "num_workers": runtime.get("num_workers", 4),
            "seed": runtime.get("seed", 42),
            "resume": runtime.get("resume", True),
            "progress_every": runtime.get("progress_every", 25),
            "pin_memory": runtime.get("pin_memory", True),
            "output_root": configured_root,
            "device_preference": runtime.get("device", "auto"),
        }
        values.update(overrides)
        return cls(**values)

    def fingerprint(self) -> str:
        payload = {
            "fse": self.fse.to_dict(),
            "output_format": self.output_format,
            "jpeg_quality": self.jpeg_quality,
            "normalize": self.normalize,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


def output_relative_path(dataset_key: str, sample: Sample, extension: str) -> Path:
    """Deterministic processed path that preserves patient/video/split structure."""
    key_root = Path(dataset_key)
    if sample.dataset == "CADICA":
        patient = _safe_component(sample.patient_id or "unknown_patient")
        video = sample.extra.get("original_video_id")
        if not video and sample.video_id:
            video = sample.video_id.split("/")[-1]
        video = _safe_component(video or "unknown_video")
        frame = _safe_component(sample.frame_id or sample.sample_id.replace("/", "_"))
        return key_root / "images" / patient / video / f"{frame}.{extension}"
    if sample.dataset == "ARCADE":
        source_split = sample.labels.get("source_split") or sample.split or "unknown_split"
        image_id = sample.frame_id or sample.extra.get("image_id") or sample.sample_id.replace("/", "_")
        return key_root / "images" / _safe_component(str(source_split)) / f"{_safe_component(str(image_id))}.{extension}"
    return key_root / "images" / f"{_safe_component(sample.sample_id)}.{extension}"


def _build_record(
    sample: Sample,
    dataset_key: str,
    settings: PreprocessingSettings,
    split: str | None,
    original_shape: tuple[int, int],
    processed_shape: tuple[int, int],
    metrics: dict[str, Any],
    processed_relpath: Path,
) -> dict[str, Any]:
    original_height, original_width = int(original_shape[0]), int(original_shape[1])
    processed_height, processed_width = int(processed_shape[0]), int(processed_shape[1])
    scale_x = processed_width / original_width if original_width else 1.0
    scale_y = processed_height / original_height if original_height else 1.0

    if abs(scale_x - 1.0) > 1e-9 or abs(scale_y - 1.0) > 1e-9:
        annotations = scale_annotations(
            sample.annotations, scale_x, scale_y, new_size=(processed_width, processed_height)
        )
    else:
        annotations = sample.annotations

    return {
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "task": sample.labels.get("task"),
        "patient_id": sample.patient_id,
        "video_id": sample.video_id,
        "frame_id": sample.frame_id,
        "split": split,
        "source_split": sample.labels.get("source_split"),
        "source_image_path": sample.image_path,
        "processed_relpath": processed_relpath.as_posix(),
        "source_annotation_path": sample.annotation_path,
        "annotations": [annotation.to_dict() for annotation in annotations],
        "annotation_count": len(annotations),
        "labels": copy.deepcopy(sample.labels),
        "extra": copy.deepcopy(sample.extra),
        "original_image": {"width": original_width, "height": original_height},
        "processed_image": {
            "width": processed_width,
            "height": processed_height,
            "format": settings.output_format,
        },
        "metrics": metrics,
    }


class _FSEDataset(Dataset):
    """Worker-side FSE processing; returns one processed image + metadata record."""

    def __init__(
        self,
        samples: list[Sample],
        dataset_key: str,
        settings: PreprocessingSettings,
        split_lookup: dict[str, str],
    ) -> None:
        self.samples = samples
        self.dataset_key = dataset_key
        self.settings = settings
        self.split_lookup = split_lookup
        self.processor = FSEPreprocessor(settings.fse)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        start = time.perf_counter()
        try:
            stages = self.processor.process(sample.image_path, return_stages=True)
            elapsed = time.perf_counter() - start
            metrics = compare_preprocessing(
                stages["original"], stages["gaussian"], stages["fse"], elapsed
            )
            split = self.split_lookup.get(sample.sample_id) or sample.labels.get("source_split")
            relative_path = output_relative_path(
                self.dataset_key, sample, self.settings.output_format
            )
            record = _build_record(
                sample,
                self.dataset_key,
                self.settings,
                split,
                stages["original"].shape[:2],
                stages["fse"].shape[:2],
                metrics,
                relative_path,
            )
            return {
                "sample_id": sample.sample_id,
                "image": torch.from_numpy(np.ascontiguousarray(stages["fse"])),
                "record": record,
                "error": None,
            }
        except Exception as exc:  # corrupted/missing inputs must be reported, not hidden
            return {
                "sample_id": sample.sample_id,
                "source_image_path": sample.image_path,
                "image": None,
                "record": None,
                "error": f"{type(exc).__name__}: {exc}",
            }


def preprocessing_collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


class DatasetPreprocessor:
    """Process one dataset/task with resumable, batched FSE preprocessing."""

    def __init__(
        self,
        dataset_name: str,
        dataset_config: dict[str, Any],
        pipeline_config: dict[str, Any] | None = None,
        dataset_key: str | None = None,
        output_root: Path | str | None = None,
        settings: PreprocessingSettings | None = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.pipeline_config = pipeline_config or {}
        self.dataset_key = dataset_key or dataset_name
        self.loader = create_loader(dataset_name, dataset_config)
        if not self.loader.available:
            raise DatasetNotFoundError(
                f"Dataset '{dataset_name}' is unavailable at {self.loader.root}"
            )
        self.samples = sorted(self.loader.load_samples(), key=lambda sample: sample.sample_id)
        self.settings = settings or PreprocessingSettings.from_pipeline_config(
            self.pipeline_config, output_root=output_root
        )
        if output_root is not None:
            self.settings.output_root = resolve_path(output_root)
        self.output_root = self.settings.output_root
        self.output_dir = self.output_root / Path(self.dataset_key)
        self.slug = _safe_slug(self.dataset_key.replace("/", "_"))
        self.index_path = self.output_dir / "metadata" / "preprocessing_index.json"
        self.progress_path = self.output_root / "preprocessing_logs" / f"{self.slug}.jsonl"
        self.split_lookup = load_split_lookup(
            self.pipeline_config.get("data", {}).get("splits_dir", "data/splits"),
            dataset_name,
        )
        self.summary: dict[str, Any] | None = None

    def effective_split(self, sample: Sample) -> str | None:
        return self.split_lookup.get(sample.sample_id) or sample.labels.get("source_split")

    def select_samples(
        self,
        limit: int | None = None,
        split_filter: str | None = None,
        sample_ids: set[str] | None = None,
    ) -> tuple[list[Sample], dict[str, Any]]:
        targets = list(self.samples)
        if sample_ids:
            targets = [sample for sample in targets if sample.sample_id in sample_ids]
        if split_filter and split_filter.lower() != "all":
            targets = [
                sample
                for sample in targets
                if str(self.effective_split(sample)).lower() == split_filter.lower()
            ]

        selection: dict[str, Any] = {
            "requested_limit": limit,
            "split_filter": split_filter,
            "available_samples": len(self.samples),
            "selected_samples": len(targets),
        }
        if limit is not None and int(limit) > 0 and int(limit) < len(targets):
            indices = sorted(set(np.linspace(0, len(targets) - 1, num=int(limit), dtype=int)))
            targets = [targets[index] for index in indices]
            selection["selection_mode"] = "evenly_spaced"
            selection["selected_samples"] = len(targets)
        else:
            selection["selection_mode"] = "all"
        return targets, selection

    def _load_existing_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {}
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if payload.get("config_fingerprint") != self.settings.fingerprint():
            return {}
        return {record["sample_id"]: record for record in payload.get("records", [])}

    def _load_completed(self) -> set[str]:
        completed: set[str] = set()
        if not self.settings.resume or not self.progress_path.is_file():
            return completed
        fingerprint = self.settings.fingerprint()
        for line in self.progress_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("config_fingerprint") != fingerprint or entry.get("status") != "ok":
                continue
            sample_id = str(entry.get("sample_id"))
            relative = entry.get("processed_relpath")
            if relative and (self.output_root / relative).is_file():
                completed.add(sample_id)
        return completed

    def _append_progress(self, entry: dict[str, Any]) -> None:
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        with self.progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def _write_index(self, records: dict[str, dict[str, Any]], selection: dict[str, Any]) -> None:
        payload = {
            "dataset": self.dataset_name,
            "dataset_key": self.dataset_key,
            "task": self.dataset_config.get("task"),
            "config_fingerprint": self.settings.fingerprint(),
            "fse": self.settings.fse.to_dict(),
            "output_format": self.settings.output_format,
            "selection": selection,
            "records": [records[key] for key in sorted(records)],
        }
        _atomic_write_json(self.index_path, payload)

    def _write_cadica_metadata(self) -> Path | None:
        metadata = getattr(self.loader, "patient_metadata", None)
        if not metadata:
            return None
        path = self.output_dir / "metadata" / "clinical_metadata.json"
        _atomic_write_json(
            path,
            {
                "source": str(getattr(self.loader, "root", "")) + "/metadata.xlsx",
                "patients": metadata,
                "note": "Copied from CADICA metadata.xlsx; values are not modified.",
            },
        )
        return path

    def _write_arcade_annotations(self, records: dict[str, dict[str, Any]]) -> list[Path]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for record in records.values():
            source_path = record.get("source_annotation_path")
            if source_path:
                grouped.setdefault(str(source_path), []).append(record)

        written: list[Path] = []
        for source_path, group in sorted(grouped.items()):
            source = Path(source_path)
            try:
                data = json.loads(source.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            records_by_image = {
                int(record["extra"].get("image_id", record.get("frame_id"))): record
                for record in group
                if record.get("extra", {}).get("image_id", record.get("frame_id")) is not None
            }
            selected_ids = set(records_by_image)
            updated_images: list[dict[str, Any]] = []
            scale_by_image: dict[int, tuple[float, float]] = {}
            for image in data.get("images", []):
                image_id = int(image["id"])
                if image_id not in selected_ids:
                    continue
                record = records_by_image[image_id]
                updated = copy.deepcopy(image)
                updated["source_file_name"] = image.get("file_name")
                output_path = self.output_root / record["processed_relpath"]
                updated["file_name"] = Path(
                    os.path.relpath(output_path, self.output_dir)
                ).as_posix()
                updated["width"] = record["processed_image"]["width"]
                updated["height"] = record["processed_image"]["height"]
                updated_images.append(updated)
                original_width = record["original_image"]["width"]
                original_height = record["original_image"]["height"]
                scale_by_image[image_id] = (
                    updated["width"] / original_width if original_width else 1.0,
                    updated["height"] / original_height if original_height else 1.0,
                )

            updated_annotations: list[dict[str, Any]] = []
            for annotation in data.get("annotations", []):
                image_id = annotation.get("image_id")
                if image_id is None or int(image_id) not in selected_ids:
                    continue
                scale_x, scale_y = scale_by_image.get(int(image_id), (1.0, 1.0))
                if abs(scale_x - 1.0) > 1e-9 or abs(scale_y - 1.0) > 1e-9:
                    updated_annotations.append(scale_coco_annotation(annotation, scale_x, scale_y))
                else:
                    updated_annotations.append(copy.deepcopy(annotation))

            payload = {
                "info": copy.deepcopy(data.get("info", {})),
                "licenses": copy.deepcopy(data.get("licenses", [])),
                "categories": copy.deepcopy(data.get("categories", [])),
                "images": updated_images,
                "annotations": updated_annotations,
                "preprocessing": {
                    "source_json": str(source),
                    "config_fingerprint": self.settings.fingerprint(),
                    "note": "Annotations and categories preserved; file_name points to FSE output.",
                },
            }
            target = self.output_dir / "annotations" / f"{source.stem}.json"
            _atomic_write_json(target, payload)
            written.append(target)
        return written

    def process(
        self,
        limit: int | None = None,
        split_filter: str | None = None,
        sample_ids: set[str] | None = None,
        batch_size: int | None = None,
        num_workers: int | None = None,
        resume: bool | None = None,
    ) -> dict[str, Any]:
        if batch_size is not None:
            self.settings.batch_size = int(max(1, batch_size))
        if num_workers is not None:
            self.settings.num_workers = int(max(0, num_workers))
        if resume is not None:
            self.settings.resume = bool(resume)

        targets, selection = self.select_samples(limit, split_filter, sample_ids)
        fingerprint = self.settings.fingerprint()
        existing_records = self._load_existing_index()
        completed = self._load_completed()

        pending: list[Sample] = []
        skipped_existing = 0
        for sample in targets:
            relative = self._record_relative_path(sample)
            has_output = (self.output_root / relative).is_file()
            if (
                self.settings.resume
                and sample.sample_id in completed
                and sample.sample_id in existing_records
                and has_output
            ):
                skipped_existing += 1
                continue
            pending.append(sample)

        device = resolve_device(self.settings.device_preference)
        pin_memory = dataloader_pin_memory(device, self.settings.pin_memory)
        failures: list[dict[str, Any]] = []
        processed_this_run = 0
        run_start = time.perf_counter()

        if pending:
            dataset = _FSEDataset(pending, self.dataset_key, self.settings, self.split_lookup)
            loader = DataLoader(
                dataset,
                batch_size=self.settings.batch_size,
                shuffle=False,
                num_workers=self.settings.num_workers,
                pin_memory=pin_memory,
                collate_fn=preprocessing_collate,
                persistent_workers=self.settings.num_workers > 0,
            )
            try:
                from tqdm.auto import tqdm

                iterator = tqdm(loader, total=len(loader), desc=f"FSE {self.dataset_key}", unit="batch")
            except Exception:
                iterator = loader

            for batch in iterator:
                for item in batch:
                    sample_id = item["sample_id"]
                    if item["error"] is not None:
                        failures.append(
                            {
                                "sample_id": sample_id,
                                "source_image_path": item.get("source_image_path"),
                                "error": item["error"],
                            }
                        )
                        self._append_progress(
                            {
                                "config_fingerprint": fingerprint,
                                "sample_id": sample_id,
                                "status": "failed",
                                "error": item["error"],
                            }
                        )
                        continue

                    record = item["record"]
                    output_path = self.output_root / record["processed_relpath"]
                    try:
                        _atomic_save_image(item["image"].numpy(), output_path, self.settings)
                    except Exception as exc:
                        failures.append(
                            {
                                "sample_id": sample_id,
                                "source_image_path": record.get("source_image_path"),
                                "error": f"write_error: {exc}",
                            }
                        )
                        self._append_progress(
                            {
                                "config_fingerprint": fingerprint,
                                "sample_id": sample_id,
                                "status": "failed",
                                "error": f"write_error: {exc}",
                            }
                        )
                        continue
                    record["processed_image_path"] = str(output_path)
                    existing_records[sample_id] = record
                    processed_this_run += 1
                    self._append_progress(
                        {
                            "config_fingerprint": fingerprint,
                            "sample_id": sample_id,
                            "status": "ok",
                            "processed_relpath": record["processed_relpath"],
                        }
                    )

        records = dict(existing_records)
        for sample in targets:
            sample_id = sample.sample_id
            if sample_id in records:
                continue
            if self.settings.resume and sample_id in completed:
                continue
        self._write_index(records, selection)

        clinical_metadata_path = self._write_cadica_metadata() if self.dataset_name == "CADICA" else None
        annotation_files: list[Path] = []
        if self.dataset_name == "ARCADE":
            annotation_files = self._write_arcade_annotations(records)

        metrics = [record["metrics"] for record in records.values() if record.get("metrics")]
        split_counts = Counter(
            str(record.get("split") or record.get("source_split") or "unknown")
            for record in records.values()
        )
        task_value = self.dataset_config.get("task")
        summary = {
            "dataset": self.dataset_name,
            "dataset_key": self.dataset_key,
            "task": task_value,
            "source_root": str(getattr(self.loader, "root", "")),
            "output_dir": str(self.output_dir),
            "index_path": str(self.index_path),
            "annotation_files": [str(path) for path in annotation_files],
            "clinical_metadata_path": str(clinical_metadata_path) if clinical_metadata_path else None,
            "config_fingerprint": fingerprint,
            "fse": self.settings.fse.to_dict(),
            "output_format": self.settings.output_format,
            "selection": selection,
            "requested_targets": len(targets),
            "processed_this_run": processed_this_run,
            "skipped_existing": skipped_existing,
            "failed_this_run": len(failures),
            "failures": failures,
            "indexed_records": len(records),
            "annotation_images": sum(1 for record in records.values() if record.get("annotations")),
            "annotation_boxes": sum(
                1
                for record in records.values()
                for annotation in record.get("annotations", [])
                if annotation.get("bbox") is not None
            ),
            "annotation_polygons": sum(
                1
                for record in records.values()
                for annotation in record.get("annotations", [])
                if annotation.get("segmentation") is not None
            ),
            "split_counts": dict(split_counts),
            "source_loader_issue_count": len(getattr(self.loader, "issues", [])),
            "source_loader_issues": getattr(self.loader, "issues", [])[:50],
            "timings": {
                "run_seconds": time.perf_counter() - run_start,
                "average_seconds_per_processed_image": (
                    (time.perf_counter() - run_start) / processed_this_run
                    if processed_this_run
                    else None
                ),
            },
            "metrics": aggregate_metrics(metrics),
            "device": {
                "resolved": str(device),
                "pin_memory": pin_memory,
                "info": get_device_info(),
            },
        }
        _atomic_write_json(self.output_dir / "metadata" / "preprocessing_summary.json", summary)
        self.summary = summary
        return summary

    def _record_relative_path(self, sample: Sample) -> Path:
        return output_relative_path(self.dataset_key, sample, self.settings.output_format)


def build_preprocessing_jobs(
    dataset_config: dict[str, Any],
    requested: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Expand configured datasets into CADICA / ARCADE stenosis / ARCADE syntax jobs."""
    jobs: list[dict[str, Any]] = []
    entries = dataset_config.get("datasets", {})
    for name, config in entries.items():
        loader_type = str(config.get("type", name)).lower()
        if loader_type == "cadica":
            jobs.append(
                {
                    "key": "CADICA",
                    "dataset_name": name,
                    "dataset_key": str(config.get("processed_subdir", "CADICA")),
                    "task": None,
                    "config": copy.deepcopy(config),
                }
            )
        elif loader_type == "arcade":
            subdir = str(config.get("processed_subdir", "ARCADE"))
            tasks = config.get("tasks_available") or [config.get("task", "stenosis")]
            for task in tasks:
                task_config = copy.deepcopy(config)
                task_config["task"] = task
                jobs.append(
                    {
                        "key": f"ARCADE_{task}",
                        "dataset_name": name,
                        "dataset_key": f"{subdir}/{task}",
                        "task": task,
                        "config": task_config,
                    }
                )
        elif loader_type == "csh":
            jobs.append(
                {
                    "key": "CSH",
                    "dataset_name": name,
                    "dataset_key": str(config.get("processed_subdir", "CSH")),
                    "task": None,
                    "config": copy.deepcopy(config),
                }
            )

    if requested:
        wanted = set(requested)
        jobs = [
            job
            for job in jobs
            if job["key"] in wanted or job["dataset_name"] in wanted
        ]
    else:
        jobs = [
            job
            for job in jobs
            if entries.get(job["dataset_name"], {}).get("enabled", True)
        ]
    return jobs
