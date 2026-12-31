"""Dataset loaders for CADICA (ICA video frames), ARCADE (XCA images) and CSH.

Design goals:
- Inspect the actual on-disk formats instead of assuming identical layouts.
- Preserve patient/video/frame relationships and original image dimensions.
- Record missing/corrupted/malformed files in ``loader.issues`` instead of silently dropping samples.
- Never download data automatically.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.data.metadata import load_cadica_metadata, normalize_patient_id, summarize_cadica_metadata
from src.preprocessing.pipeline import list_image_files
from src.utils.config import resolve_path

SUPPORTED_GROUP_BY = {"patient", "video", "image", "sample", "frame"}


class DatasetError(RuntimeError):
    """Base error for dataset loading problems."""


class DatasetNotFoundError(DatasetError):
    """Raised when a dataset root or required structure is unavailable."""


class UnsupportedGroupByError(DatasetError):
    """Raised when an unknown grouping mode is requested."""


@dataclass
class Annotation:
    kind: str  # "bbox" | "polygon"
    category: str
    bbox: list[float] | None = None
    segmentation: list[list[float]] | None = None
    area: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Sample:
    dataset: str
    sample_id: str
    image_path: str
    patient_id: str | None = None
    video_id: str | None = None
    frame_id: str | None = None
    annotation_path: str | None = None
    annotations: list[Annotation] = field(default_factory=list)
    labels: dict[str, Any] = field(default_factory=dict)
    split: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def group_key(self, group_by: str) -> str | None:
        mode = str(group_by).lower()
        if mode == "patient":
            return self.patient_id
        if mode == "video":
            return self.video_id
        if mode in {"image", "sample", "frame"}:
            return self.sample_id
        raise UnsupportedGroupByError(
            f"Unsupported group_by='{group_by}'. Supported: {sorted(SUPPORTED_GROUP_BY)}"
        )

    def to_dict(self, include_annotations: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_annotations:
            data.pop("annotations", None)
            data["annotation_count"] = len(self.annotations)
        return data


def natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


class BaseDatasetLoader:
    dataset_name = ""

    def __init__(self, root: Path | str, config: dict[str, Any] | None = None) -> None:
        self.root = Path(root)
        self.config = config or {}
        self.issues: list[dict[str, Any]] = []
        self._resolve_root()

    def _resolve_root(self) -> None:
        pass

    @property
    def available(self) -> bool:
        return self.root.exists()

    def _record_issue(
        self,
        kind: str,
        path: Path | str | None,
        message: str,
        sample_id: str | None = None,
    ) -> None:
        self.issues.append(
            {
                "kind": kind,
                "path": str(path) if path is not None else None,
                "message": message,
                "sample_id": sample_id,
            }
        )

    def load_samples(self, **kwargs: Any) -> list[Sample]:
        raise NotImplementedError

    def inventory(self) -> dict[str, Any]:
        raise NotImplementedError

    def iter_image_files(self, **kwargs: Any) -> Iterable[Path]:
        raise NotImplementedError


class CADICALoader(BaseDatasetLoader):
    """Loader for CADICA invasive coronary angiography videos.

    Selected videos contain medical-team keyframes (``*_selectedFrames.txt``) and,
    for lesion videos, per-keyframe bounding-box files under ``groundtruth/``.
    Nonselected videos only have raw frames and are opt-in via ``include_nonselected``.
    """

    dataset_name = "CADICA"

    def __init__(self, root: Path | str, config: dict[str, Any] | None = None) -> None:
        super().__init__(root, config)
        self.include_nonselected = bool(self.config.get("include_nonselected", False))
        self.patient_metadata: dict[str, dict[str, Any]] = {}
        self.metadata_error: str | None = None
        metadata_path = self.root / "metadata.xlsx"
        if metadata_path.is_file():
            try:
                self.patient_metadata = load_cadica_metadata(metadata_path)
            except Exception as exc:  # pragma: no cover - depends on optional Excel engine
                self.metadata_error = str(exc)
                self._record_issue("metadata_error", metadata_path, str(exc))

    def _resolve_root(self) -> None:
        if not (self.root / "selectedVideos").is_dir():
            candidate = self.root / "CADICA"
            if (candidate / "selectedVideos").is_dir():
                self.root = candidate

    @property
    def available(self) -> bool:
        return (self.root / "selectedVideos").is_dir() or (
            self.root / "nonselectedVideos"
        ).is_dir()

    @staticmethod
    def _patient_dirs(base: Path) -> list[Path]:
        if not base.is_dir():
            return []
        return sorted(
            (p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: natural_key(p.name),
        )

    @classmethod
    def _video_dirs(cls, patient_dir: Path) -> list[Path]:
        return sorted(
            (p for p in patient_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: natural_key(p.name),
        )

    def _read_list_file(self, path: Path) -> set[str]:
        if not path.is_file():
            return set()
        values: set[str] = set()
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            values.add(Path(line.split()[0]).stem)
        return values

    def _selected_frames(self, video_dir: Path, patient_id: str, video_id: str) -> list[str] | None:
        candidates = sorted(video_dir.glob("*_selectedFrames.txt"))
        if not candidates:
            expected = video_dir / f"{patient_id}_{video_id}_selectedFrames.txt"
            self._record_issue(
                "missing_selected_frames",
                expected,
                "selectedFrames file missing; falling back to all PNG frames with keyframe=False",
            )
            return None
        frame_ids: list[str] = []
        seen: set[str] = set()
        for raw_line in candidates[0].read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            frame_id = Path(line.split()[0]).stem
            if frame_id not in seen:
                seen.add(frame_id)
                frame_ids.append(frame_id)
        return frame_ids

    def _image_index(self, video_dir: Path) -> dict[str, Path]:
        input_dir = video_dir / "input"
        return {path.stem: path for path in list_image_files(input_dir)}

    def _parse_groundtruth_file(self, path: Path, sample_id: str | None = None) -> list[Annotation]:
        annotations: list[Annotation] = []
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            self._record_issue("annotation_read_error", path, str(exc), sample_id)
            return annotations
        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                self._record_issue(
                    "malformed_annotation",
                    path,
                    f"line {line_number}: expected 'x y w h category', got: {line!r}",
                    sample_id,
                )
                continue
            try:
                x, y, width, height = (float(value) for value in parts[:4])
            except ValueError:
                self._record_issue(
                    "malformed_annotation",
                    path,
                    f"line {line_number}: non-numeric bbox in {line!r}",
                    sample_id,
                )
                continue
            if width <= 0 or height <= 0:
                self._record_issue(
                    "invalid_annotation",
                    path,
                    f"line {line_number}: non-positive box size ({width}, {height})",
                    sample_id,
                )
                continue
            annotations.append(
                Annotation(
                    kind="bbox",
                    category=" ".join(parts[4:]),
                    bbox=[x, y, width, height],
                )
            )
        return annotations

    def _resolve_video_label(
        self,
        patient_id: str,
        video_id: str,
        lesion_set: set[str],
        nonlesion_set: set[str],
    ) -> str:
        in_lesion = video_id in lesion_set
        in_nonlesion = video_id in nonlesion_set
        if in_lesion and in_nonlesion:
            self._record_issue(
                "conflicting_video_label",
                self.root,
                f"{patient_id}/{video_id} listed in both lesionVideos.txt and nonlesionVideos.txt",
            )
            return "conflict"
        if in_lesion:
            return "lesion"
        if in_nonlesion:
            return "nonlesion"
        self._record_issue(
            "missing_video_label",
            self.root,
            f"{patient_id}/{video_id} not listed in lesionVideos.txt or nonlesionVideos.txt",
        )
        return "unknown"

    def load_samples(self, include_nonselected: bool | None = None) -> list[Sample]:
        if not self.available:
            raise DatasetNotFoundError(f"CADICA dataset root not found: {self.root}")
        if include_nonselected is None:
            include_nonselected = self.include_nonselected

        samples: list[Sample] = []
        sources: list[tuple[str, bool]] = [("selectedVideos", True)]
        if include_nonselected:
            sources.append(("nonselectedVideos", False))

        for source_name, is_selected in sources:
            base = self.root / source_name
            if not base.is_dir():
                continue
            for patient_dir in self._patient_dirs(base):
                patient_id = patient_dir.name
                lesion_set = self._read_list_file(patient_dir / "lesionVideos.txt")
                nonlesion_set = self._read_list_file(patient_dir / "nonlesionVideos.txt")
                for video_dir in self._video_dirs(patient_dir):
                    video_id_raw = video_dir.name
                    video_key = f"{patient_id}/{video_id_raw}"
                    image_index = self._image_index(video_dir)
                    input_dir = video_dir / "input"

                    if is_selected:
                        video_label = self._resolve_video_label(
                            patient_id, video_id_raw, lesion_set, nonlesion_set
                        )
                        selected = self._selected_frames(video_dir, patient_id, video_id_raw)
                        if selected is None:
                            frame_ids = sorted(image_index, key=natural_key)
                            is_keyframe = False
                        else:
                            frame_ids = selected
                            is_keyframe = True

                        for frame_id in frame_ids:
                            image_path = image_index.get(frame_id)
                            if image_path is None:
                                image_path = input_dir / f"{frame_id}.png"
                                self._record_issue(
                                    "missing_image",
                                    image_path,
                                    f"keyframe image missing for {video_key}/{frame_id}",
                                    sample_id=f"{video_key}/{frame_id}",
                                )

                            annotations: list[Annotation] = []
                            annotation_path: Path | None = None
                            gt_file = video_dir / "groundtruth" / f"{frame_id}.txt"
                            if gt_file.is_file():
                                annotation_path = gt_file
                                annotations = self._parse_groundtruth_file(
                                    gt_file, sample_id=f"{video_key}/{frame_id}"
                                )
                            elif video_label == "lesion":
                                self._record_issue(
                                    "missing_annotation",
                                    gt_file,
                                    "lesion-video keyframe has no groundtruth file",
                                    sample_id=f"{video_key}/{frame_id}",
                                )

                            labels = {
                                "video_label": video_label,
                                "source_folder": source_name,
                                "is_keyframe": is_keyframe,
                                "has_lesion_annotations": len(annotations) > 0,
                                "lesion_annotation_count": len(annotations),
                                "has_clinical_metadata": patient_id in self.patient_metadata,
                            }
                            samples.append(
                                Sample(
                                    dataset=self.dataset_name,
                                    sample_id=f"{video_key}/{frame_id}",
                                    image_path=str(image_path),
                                    patient_id=patient_id,
                                    video_id=video_key,
                                    frame_id=frame_id,
                                    annotation_path=str(annotation_path) if annotation_path else None,
                                    annotations=annotations,
                                    labels=labels,
                                    extra={
                                        "original_patient_id": patient_id,
                                        "original_video_id": video_id_raw,
                                        "source_folder": source_name,
                                    },
                                )
                            )
                    else:
                        for frame_id, image_path in sorted(
                            image_index.items(), key=lambda item: natural_key(item[0])
                        ):
                            samples.append(
                                Sample(
                                    dataset=self.dataset_name,
                                    sample_id=f"{video_key}/{frame_id}",
                                    image_path=str(image_path),
                                    patient_id=patient_id,
                                    video_id=video_key,
                                    frame_id=frame_id,
                                    labels={
                                        "video_label": "nonselected",
                                        "source_folder": source_name,
                                        "is_keyframe": False,
                                        "has_lesion_annotations": False,
                                        "lesion_annotation_count": 0,
                                        "has_clinical_metadata": patient_id in self.patient_metadata,
                                    },
                                    extra={
                                        "original_patient_id": patient_id,
                                        "original_video_id": video_id_raw,
                                        "source_folder": source_name,
                                    },
                                )
                            )
        return samples

    def iter_image_files(self, include_nonselected: bool = True) -> Iterable[Path]:
        sources = ["selectedVideos"]
        if include_nonselected:
            sources.append("nonselectedVideos")
        for source in sources:
            base = self.root / source
            for patient_dir in self._patient_dirs(base):
                for video_dir in self._video_dirs(patient_dir):
                    yield from list_image_files(video_dir / "input")

    def inventory(self) -> dict[str, Any]:
        patients: set[str] = set()
        counts = {
            "videos_selected": 0,
            "videos_nonselected": 0,
            "images_selected": 0,
            "images_nonselected": 0,
            "keyframes_total": 0,
            "groundtruth_txt_files": 0,
            "groundtruth_mat_files": 0,
        }
        video_label_counts: Counter[str] = Counter()
        keyframes_by_label: Counter[str] = Counter()

        for source_name, is_selected in [
            ("selectedVideos", True),
            ("nonselectedVideos", False),
        ]:
            base = self.root / source_name
            if not base.is_dir():
                continue
            for patient_dir in self._patient_dirs(base):
                patients.add(patient_dir.name)
                lesion_set = self._read_list_file(patient_dir / "lesionVideos.txt")
                nonlesion_set = self._read_list_file(patient_dir / "nonlesionVideos.txt")
                for video_dir in self._video_dirs(patient_dir):
                    image_files = list_image_files(video_dir / "input")
                    image_count = len(image_files)
                    if is_selected:
                        counts["videos_selected"] += 1
                        counts["images_selected"] += image_count
                        label = self._resolve_video_label(
                            patient_dir.name, video_dir.name, lesion_set, nonlesion_set
                        )
                        video_label_counts[label] += 1
                        selected = self._selected_frames(video_dir, patient_dir.name, video_dir.name)
                        image_stems = {path.stem for path in image_files}
                        frame_ids = selected if selected is not None else sorted(image_stems, key=natural_key)
                        kf_count = len(frame_ids)
                        counts["keyframes_total"] += kf_count
                        keyframes_by_label[label] += kf_count
                        for frame_id in frame_ids:
                            if frame_id not in image_stems:
                                self._record_issue(
                                    "missing_image",
                                    video_dir / "input" / f"{frame_id}.png",
                                    f"keyframe image missing for {patient_dir.name}/{video_dir.name}/{frame_id}",
                                    sample_id=f"{patient_dir.name}/{video_dir.name}/{frame_id}",
                                )
                        gt_dir = video_dir / "groundtruth"
                        gt_stems: set[str] = set()
                        if gt_dir.is_dir():
                            gt_text_files = [p for p in gt_dir.glob("*.txt") if p.is_file()]
                            gt_stems = {p.stem for p in gt_text_files}
                            counts["groundtruth_txt_files"] += len(gt_text_files)
                            counts["groundtruth_mat_files"] += sum(
                                1 for p in gt_dir.glob("*.mat") if p.is_file()
                            )
                        if label == "lesion":
                            for frame_id in frame_ids:
                                if frame_id not in gt_stems:
                                    self._record_issue(
                                        "missing_annotation",
                                        gt_dir / f"{frame_id}.txt",
                                        "lesion-video keyframe has no groundtruth file",
                                        sample_id=f"{patient_dir.name}/{video_dir.name}/{frame_id}",
                                    )
                    else:
                        counts["videos_nonselected"] += 1
                        counts["images_nonselected"] += image_count

        return {
            "dataset": self.dataset_name,
            "root": str(self.root),
            "patients": len(patients),
            "patient_ids": sorted(patients, key=natural_key),
            "videos_total": counts["videos_selected"] + counts["videos_nonselected"],
            "images_total": counts["images_selected"] + counts["images_nonselected"],
            "video_label_counts": dict(video_label_counts),
            "keyframes_by_label": dict(keyframes_by_label),
            **counts,
            "metadata_available": bool(self.patient_metadata),
            "metadata_error": self.metadata_error,
            "metadata_summary": summarize_cadica_metadata(self.patient_metadata),
        }

    def collect_annotation_stats(self) -> dict[str, Any]:
        """Count bbox annotations and categories across all lesion groundtruth files."""
        boxes_total = 0
        files_with_annotations = 0
        files_total = 0
        categories: Counter[str] = Counter()
        invalid_lines = 0
        for source in ["selectedVideos"]:
            base = self.root / source
            for patient_dir in self._patient_dirs(base):
                for video_dir in self._video_dirs(patient_dir):
                    gt_dir = video_dir / "groundtruth"
                    if not gt_dir.is_dir():
                        continue
                    for gt_file in sorted(gt_dir.glob("*.txt")):
                        files_total += 1
                        frame_boxes = 0
                        for raw_line in gt_file.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines():
                            line = raw_line.strip()
                            if not line or line.startswith("#"):
                                continue
                            parts = line.split()
                            if len(parts) < 5:
                                invalid_lines += 1
                                continue
                            try:
                                width, height = float(parts[2]), float(parts[3])
                            except ValueError:
                                invalid_lines += 1
                                continue
                            if width <= 0 or height <= 0:
                                invalid_lines += 1
                                continue
                            boxes_total += 1
                            frame_boxes += 1
                            categories[" ".join(parts[4:])] += 1
                        if frame_boxes:
                            files_with_annotations += 1
        return {
            "files_total": files_total,
            "files_with_annotations": files_with_annotations,
            "boxes_total": boxes_total,
            "categories": dict(categories),
            "invalid_lines": invalid_lines,
        }


class ARCADELoader(BaseDatasetLoader):
    """Loader for the ARCADE X-ray angiography dataset (COCO-format polygons)."""

    dataset_name = "ARCADE"
    TASK_LABELS = {
        "stenosis": "stenosis_polygon_segmentation",
        "syntax": "vessel_region_polygon_segmentation",
    }

    def __init__(
        self,
        root: Path | str,
        config: dict[str, Any] | None = None,
        task: str | None = None,
    ) -> None:
        config = config or {}
        self.task = str(task or config.get("task") or "stenosis").lower()
        if self.task not in {"stenosis", "syntax"}:
            raise DatasetError(f"Unsupported ARCADE task '{self.task}'. Use 'stenosis' or 'syntax'.")
        self.splits = list(config.get("splits") or ["train", "val", "test"])
        super().__init__(root, config)

    def _resolve_root(self) -> None:
        if not (self.root / self.task).is_dir() and (self.root / "arcade" / self.task).is_dir():
            self.root = self.root / "arcade"

    @property
    def available(self) -> bool:
        task_root = self.root / self.task
        if not task_root.is_dir():
            return False
        return any((task_root / split / "annotations" / f"{split}.json").is_file() for split in self.splits)

    def _split_paths(self, split: str) -> tuple[Path, Path, Path]:
        split_dir = self.root / self.task / split
        return split_dir, split_dir / "annotations" / f"{split}.json", split_dir / "images"

    def load_samples(self, splits: list[str] | None = None) -> list[Sample]:
        if not self.available:
            raise DatasetNotFoundError(
                f"ARCADE task '{self.task}' not found under {self.root / self.task}"
            )
        selected_splits = list(splits) if splits else self.splits
        samples: list[Sample] = []

        for split in selected_splits:
            split_dir, json_path, images_dir = self._split_paths(split)
            if not json_path.is_file():
                self._record_issue("missing_split_annotation", json_path, "COCO JSON not found")
                continue
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self._record_issue("invalid_annotation_json", json_path, str(exc))
                continue
            if not isinstance(data, dict) or "images" not in data:
                self._record_issue("invalid_annotation_json", json_path, "Missing 'images' key")
                continue

            categories = {
                int(cat["id"]): str(cat.get("name", cat["id"]))
                for cat in data.get("categories", [])
                if "id" in cat
            }
            annotations_by_image: dict[int, list[dict[str, Any]]] = {}
            for annotation in data.get("annotations", []):
                image_id = annotation.get("image_id")
                if image_id is None:
                    self._record_issue("orphan_annotation", json_path, "Annotation without image_id")
                    continue
                annotations_by_image.setdefault(int(image_id), []).append(annotation)

            image_ids = {int(image["id"]) for image in data["images"] if "id" in image}
            for image_id in annotations_by_image:
                if image_id not in image_ids:
                    self._record_issue(
                        "orphan_annotation",
                        json_path,
                        f"Annotations reference unknown image_id={image_id}",
                    )

            for image in data["images"]:
                image_id = int(image["id"])
                file_name = image.get("file_name") or f"{image_id}.png"
                image_path = images_dir / file_name
                sample_id = f"{self.task}/{split}/{image_id}"
                if not image_path.is_file():
                    self._record_issue(
                        "missing_image", image_path, "Image listed in COCO JSON is missing", sample_id
                    )

                annotations: list[Annotation] = []
                categories_present: list[str] = []
                stenosis_count = 0
                for raw in annotations_by_image.get(image_id, []):
                    category_id = raw.get("category_id")
                    category_name = categories.get(int(category_id), str(category_id))
                    segmentation = raw.get("segmentation")
                    if isinstance(segmentation, dict):
                        segmentation = [segmentation.get("points", [])]
                    if not isinstance(segmentation, list):
                        segmentation = None
                    bbox = raw.get("bbox")
                    if bbox is not None and len(bbox) != 4:
                        self._record_issue(
                            "invalid_bbox",
                            json_path,
                            f"image_id={image_id} bbox has {len(bbox)} values",
                            sample_id,
                        )
                        bbox = None
                    annotation = Annotation(
                        kind="polygon",
                        category=category_name,
                        bbox=[float(v) for v in bbox] if bbox is not None else None,
                        segmentation=segmentation,
                        area=float(raw["area"]) if raw.get("area") is not None else None,
                        attributes=dict(raw.get("attributes") or {}),
                    )
                    annotations.append(annotation)
                    categories_present.append(category_name)
                    if category_name.lower() == "stenosis" or int(category_id) == 26:
                        stenosis_count += 1

                vessel_regions = sorted(
                    {name for name in categories_present if name.lower() != "stenosis"},
                    key=natural_key,
                )
                labels = {
                    "source_split": split,
                    "task": self.task,
                    "annotation_type": self.TASK_LABELS[self.task],
                    "annotation_count": len(annotations),
                    "has_annotations": len(annotations) > 0,
                    "has_stenosis_annotation": stenosis_count > 0,
                    "stenosis_annotation_count": stenosis_count,
                    "vessel_region_categories": vessel_regions,
                }
                samples.append(
                    Sample(
                        dataset=self.dataset_name,
                        sample_id=sample_id,
                        image_path=str(image_path),
                        patient_id=None,
                        video_id=None,
                        frame_id=str(image_id),
                        annotation_path=str(json_path),
                        annotations=annotations,
                        labels=labels,
                        split=split,
                        extra={
                            "image_id": image_id,
                            "file_name": file_name,
                            "width": image.get("width"),
                            "height": image.get("height"),
                            "task": self.task,
                            "patient_identifiers_available": False,
                        },
                    )
                )
        return samples

    def iter_image_files(self, splits: list[str] | None = None) -> Iterable[Path]:
        for split in list(splits) if splits else self.splits:
            _, _, images_dir = self._split_paths(split)
            yield from list_image_files(images_dir)

    def inventory(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "dataset": self.dataset_name,
            "task": self.task,
            "root": str(self.root),
            "splits": {},
            "images_total": 0,
            "annotations_total": 0,
            "images_on_disk_total": 0,
            "patient_identifiers_available": False,
            "video_sequences": 0,
        }
        aggregate_categories: Counter[str] = Counter()
        aggregate_dims: Counter[tuple[int, int]] = Counter()

        for split in self.splits:
            split_dir, json_path, images_dir = self._split_paths(split)
            if not json_path.is_file():
                result["splits"][split] = {
                    "available": False,
                    "annotation_json": str(json_path),
                    "images_json": 0,
                    "images_on_disk": len(list_image_files(images_dir)),
                    "annotations": 0,
                    "categories": {},
                }
                continue
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                result["splits"][split] = {
                    "available": False,
                    "annotation_json": str(json_path),
                    "error": str(exc),
                }
                continue

            categories = {
                int(cat["id"]): str(cat.get("name", cat["id"]))
                for cat in data.get("categories", [])
                if "id" in cat
            }
            images = data.get("images", [])
            annotations = data.get("annotations", [])
            cat_counts = Counter(
                categories.get(int(ann.get("category_id")), str(ann.get("category_id")))
                for ann in annotations
            )
            aggregate_categories.update(cat_counts)
            dims: Counter[str] = Counter()
            for image in images:
                width, height = image.get("width"), image.get("height")
                if width and height:
                    key = f"{int(width)}x{int(height)}"
                    dims[key] += 1
                    aggregate_dims[(int(width), int(height))] += 1
                file_name = image.get("file_name") or f"{image.get('id')}.png"
                image_file = images_dir / file_name
                if not image_file.is_file():
                    self._record_issue(
                        "missing_image",
                        image_file,
                        "Image listed in COCO JSON is missing",
                    )
            images_on_disk = len(list_image_files(images_dir))
            image_ids_with_ann = {int(ann["image_id"]) for ann in annotations if "image_id" in ann}
            result["splits"][split] = {
                "available": True,
                "annotation_json": str(json_path),
                "images_json": len(images),
                "images_on_disk": images_on_disk,
                "annotations": len(annotations),
                "images_with_annotations": len(image_ids_with_ann),
                "categories": dict(cat_counts),
                "dimensions_from_json": dict(dims),
            }
            result["images_total"] += len(images)
            result["annotations_total"] += len(annotations)
            result["images_on_disk_total"] += images_on_disk

        result["categories"] = dict(aggregate_categories)
        result["dimensions_from_json"] = {
            f"{w}x{h}": count for (w, h), count in aggregate_dims.items()
        }
        return result


class CSHLoader(BaseDatasetLoader):
    """Loader placeholder for the CSH coronary angiography dataset.

    CSH is not present in this repository and its exact on-disk layout has not been
    observed locally. This loader does not invent labels; if data is later placed
    under ``root``, it performs conservative generic discovery (images + matching
    masks by filename stem) and reports anything missing.
    """

    dataset_name = "CSH"
    MASK_DIR_NAMES = {"mask", "masks", "ground_truth", "groundtruth", "annotations", "labels"}

    @property
    def available(self) -> bool:
        return self.root.is_dir() and any(self.root.iterdir())

    def _discover(self) -> tuple[list[Path], dict[str, Path]]:
        image_root = self.root / "images" if (self.root / "images").is_dir() else self.root
        images = [
            path
            for path in list_image_files(image_root, recursive=True)
            if not any(part.lower() in self.MASK_DIR_NAMES for part in path.parts)
        ]
        masks: dict[str, Path] = {}
        for mask_dir_name in self.MASK_DIR_NAMES:
            mask_dir = self.root / mask_dir_name
            if mask_dir.is_dir():
                for mask in list_image_files(mask_dir, recursive=True):
                    masks[mask.stem] = mask
        return sorted(images), masks

    def load_samples(self) -> list[Sample]:
        if not self.available:
            raise DatasetNotFoundError(
                f"CSH dataset not present at {self.root}. Acquire it and place it under this path."
            )
        images, masks = self._discover()
        if not images:
            raise DatasetNotFoundError(f"No image files discovered under CSH root: {self.root}")
        samples: list[Sample] = []
        mask_stems = set(masks)
        for image_path in images:
            mask_path = masks.get(image_path.stem)
            parent_parts = image_path.relative_to(self.root).parts[:-1]
            patient_id = normalize_patient_id(parent_parts[0]) if parent_parts else None
            sample_id = str(image_path.relative_to(self.root).with_suffix(""))
            if mask_path is None:
                self._record_issue(
                    "missing_annotation",
                    image_path,
                    "No matching mask found by filename stem",
                    sample_id,
                )
            samples.append(
                Sample(
                    dataset=self.dataset_name,
                    sample_id=sample_id,
                    image_path=str(image_path),
                    patient_id=patient_id,
                    annotation_path=str(mask_path) if mask_path else None,
                    labels={
                        "annotation_type": "mask_file" if mask_path else None,
                        "has_annotations": mask_path is not None,
                        "structure": "generic_discovery",
                    },
                    extra={"parent_parts": list(parent_parts)},
                )
            )
        unused = sorted(mask_stems - {p.stem for p in images})
        for stem in unused:
            self._record_issue("orphan_annotation", masks[stem], "Mask has no matching image")
        return samples

    def iter_image_files(self) -> Iterable[Path]:
        if not self.available:
            return iter(())
        images, _ = self._discover()
        return iter(images)

    def inventory(self) -> dict[str, Any]:
        if not self.available:
            return {
                "dataset": self.dataset_name,
                "root": str(self.root),
                "available": False,
                "patients": None,
                "videos_total": 0,
                "images_total": 0,
                "annotation_files": 0,
            }
        images, masks = self._discover()
        patient_dirs = {
            path.relative_to(self.root).parts[0]
            for path in images
            if len(path.relative_to(self.root).parts) > 1
        }
        return {
            "dataset": self.dataset_name,
            "root": str(self.root),
            "available": True,
            "patients": len(patient_dirs) if patient_dirs else None,
            "videos_total": 0,
            "images_total": len(images),
            "annotation_files": len(masks),
            "patient_identifiers_available": bool(patient_dirs),
        }


LOADER_REGISTRY: dict[str, type[BaseDatasetLoader]] = {
    "cadica": CADICALoader,
    "arcade": ARCADELoader,
    "csh": CSHLoader,
}


def create_loader(dataset_name: str, dataset_config: dict[str, Any]) -> BaseDatasetLoader:
    loader_type = str(dataset_config.get("type", dataset_name)).lower()
    loader_class = LOADER_REGISTRY.get(loader_type)
    if loader_class is None:
        raise DatasetError(
            f"Unknown dataset type '{loader_type}' for '{dataset_name}'. "
            f"Known types: {sorted(LOADER_REGISTRY)}"
        )
    root = dataset_config.get("root")
    if root is None:
        raise DatasetError(f"Dataset '{dataset_name}' has no 'root' configured")
    resolved_root = resolve_path(root)
    if loader_class is ARCADELoader:
        return ARCADELoader(resolved_root, dataset_config, task=dataset_config.get("task"))
    return loader_class(resolved_root, dataset_config)
