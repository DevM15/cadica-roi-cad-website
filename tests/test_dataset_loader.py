"""Tests for dataset discovery, loading, annotations and error handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.dataset_loader import (
    ARCADELoader,
    CADICALoader,
    CSHLoader,
    DatasetError,
    DatasetNotFoundError,
)
from src.preprocessing.pipeline import (
    ImageLoadError,
    PreprocessingPipeline,
    load_image,
    probe_image,
)


def test_cadica_discovery_annotations_and_metadata(cadica_root: Path):
    loader = CADICALoader(cadica_root)
    assert loader.available
    samples = loader.load_samples()

    by_id = {sample.sample_id: sample for sample in samples}
    assert len(samples) == 8  # 2 keyframes p1/v1 + 1 p1/v2 + 1 p2/v1 + 2 p2/v3 + 1 p3/v1 + 1 p4/v1
    assert set(sample.patient_id for sample in samples) == {"p1", "p2", "p3", "p4"}
    assert all(sample.video_id and sample.video_id.startswith(sample.patient_id + "/") for sample in samples)

    lesion_frame = by_id["p1/v1/p1_v1_00001"]
    assert lesion_frame.labels["video_label"] == "lesion"
    assert lesion_frame.labels["is_keyframe"] is True
    assert len(lesion_frame.annotations) == 1
    annotation = lesion_frame.annotations[0]
    assert annotation.kind == "bbox"
    assert annotation.bbox == [5.0, 6.0, 10.0, 12.0]
    assert annotation.category == "p0_20"
    assert lesion_frame.annotation_path and Path(lesion_frame.annotation_path).name == "p1_v1_00001.txt"
    assert Path(lesion_frame.image_path).is_file()

    empty_frame = by_id["p1/v1/p1_v1_00002"]
    assert empty_frame.annotations == []
    assert empty_frame.annotation_path is not None

    nonlesion_frame = by_id["p1/v2/p1_v2_00001"]
    assert nonlesion_frame.labels["video_label"] == "nonlesion"
    assert nonlesion_frame.annotations == []
    assert nonlesion_frame.annotation_path is None

    # Default load excludes nonselectedVideos frames
    assert "p1/v9/p1_v9_00001" not in by_id
    with_nonselected = loader.load_samples(include_nonselected=True)
    ids_with_nonselected = {sample.sample_id: sample for sample in with_nonselected}
    assert "p1/v9/p1_v9_00001" in ids_with_nonselected
    assert ids_with_nonselected["p1/v9/p1_v9_00001"].labels["source_folder"] == "nonselectedVideos"
    assert ids_with_nonselected["p1/v9/p1_v9_00001"].labels["is_keyframe"] is False

    # Metadata loaded for all patients
    assert len(loader.patient_metadata) == 4
    assert loader.patient_metadata["p1"]["Sex"] == "M"
    assert lesion_frame.labels["has_clinical_metadata"] is True


def test_cadica_missing_files_are_reported_not_silently_dropped(cadica_root: Path):
    loader = CADICALoader(cadica_root)
    samples = loader.load_samples()
    sample_ids = {sample.sample_id for sample in samples}

    # Missing keyframe image stays in sample list and is recorded as an issue
    missing_sample_id = "p2/v3/p2_v3_00002"
    assert missing_sample_id in sample_ids
    missing_sample = next(s for s in samples if s.sample_id == missing_sample_id)
    assert not Path(missing_sample.image_path).is_file()
    assert any(
        issue["kind"] == "missing_image" and issue["sample_id"] == missing_sample_id
        for issue in loader.issues
    )

    # Lesion video keyframe with no groundtruth txt is reported
    assert any(
        issue["kind"] == "missing_annotation" and issue["sample_id"] == missing_sample_id
        for issue in loader.issues
    )


def test_cadica_inventory_and_annotation_stats(cadica_root: Path):
    loader = CADICALoader(cadica_root)
    inv = loader.inventory()
    assert inv["patients"] == 4
    assert inv["videos_selected"] == 6
    assert inv["videos_nonselected"] == 1
    assert inv["images_nonselected"] == 2
    assert inv["keyframes_total"] == 8
    assert inv["video_label_counts"] == {"lesion": 4, "nonlesion": 2}
    assert inv["metadata_available"] is True

    stats = loader.collect_annotation_stats()
    assert stats["boxes_total"] == 3
    assert stats["files_total"] == 4
    assert stats["invalid_lines"] == 0


def test_arcade_discovery_and_polygon_annotations(arcade_root: Path):
    loader = ARCADELoader(arcade_root, {"splits": ["train"]}, task="stenosis")
    assert loader.available
    samples = loader.load_samples()
    assert len(samples) == 3

    by_id = {sample.sample_id: sample for sample in samples}
    annotated = by_id["stenosis/train/1"]
    assert annotated.patient_id is None
    assert annotated.video_id is None
    assert annotated.split == "train"
    assert annotated.labels["has_stenosis_annotation"] is True
    assert annotated.labels["annotation_count"] == 1
    assert len(annotated.annotations) == 1
    annotation = annotated.annotations[0]
    assert annotation.kind == "polygon"
    assert annotation.category == "stenosis"
    assert annotation.bbox == [4.0, 4.0, 6.0, 6.0]
    assert annotation.segmentation == [[4.0, 4.0, 10.0, 4.0, 10.0, 10.0, 4.0, 10.0]]
    assert annotation.attributes == {"occluded": False}

    unannotated = by_id["stenosis/train/2"]
    assert unannotated.annotations == []
    assert unannotated.labels["has_annotations"] is False

    # Image 3 is listed in JSON but absent on disk; sample kept and issue recorded
    missing = by_id["stenosis/train/3"]
    assert not Path(missing.image_path).is_file()
    assert any(issue["kind"] == "missing_image" for issue in loader.issues)

    inv = loader.inventory()
    assert inv["images_total"] == 3
    assert inv["images_on_disk_total"] == 2
    assert inv["annotations_total"] == 1
    assert inv["categories"] == {"stenosis": 1}


def test_arcade_rejects_unknown_task(arcade_root: Path):
    with pytest.raises(DatasetError):
        ARCADELoader(arcade_root, {"splits": ["train"]}, task="invalid")


def test_arcade_unavailable_when_missing(tmp_path: Path):
    loader = ARCADELoader(tmp_path / "missing", {"splits": ["train"]}, task="stenosis")
    assert not loader.available
    with pytest.raises(DatasetNotFoundError):
        loader.load_samples()


def test_csh_unavailable_is_reported_honestly(tmp_path: Path):
    loader = CSHLoader(tmp_path / "missing_csh")
    assert not loader.available
    inventory = loader.inventory()
    assert inventory["available"] is False
    assert inventory["images_total"] == 0
    with pytest.raises(DatasetNotFoundError):
        loader.load_samples()


def test_image_loading_and_preprocessing(cadica_root: Path):
    image_path = cadica_root / "selectedVideos" / "p1" / "v1" / "input" / "p1_v1_00001.png"
    info = probe_image(image_path)
    assert (info["width"], info["height"], info["format"]) == (32, 24, "PNG")

    image = load_image(image_path)
    assert isinstance(image, np.ndarray)
    assert image.shape == (24, 32)
    assert image.dtype == np.uint8

    pipeline = PreprocessingPipeline(grayscale=True, resize_to=(16, 12))
    processed = pipeline.process(image_path)
    assert processed.shape == (12, 16)

    preserve_pipeline = PreprocessingPipeline(grayscale=True, resize_to=None)
    assert preserve_pipeline.process(image_path).shape == (24, 32)


def test_missing_and_corrupted_image_handling(cadica_root: Path, tmp_path: Path):
    corrupt_path = (
        cadica_root / "selectedVideos" / "p3" / "v1" / "input" / "p3_v1_99999.png"
    )
    with pytest.raises(ImageLoadError):
        probe_image(corrupt_path)
    with pytest.raises(ImageLoadError):
        load_image(corrupt_path)

    missing_path = tmp_path / "does_not_exist.png"
    with pytest.raises(ImageLoadError):
        probe_image(missing_path)
    with pytest.raises(ImageLoadError):
        load_image(missing_path)
