"""Tests for direct source-file and COCO geometry verification."""

from __future__ import annotations

import json
from pathlib import Path

from src.preprocessing.dataset_preprocessor import DatasetPreprocessor, PreprocessingSettings
from src.preprocessing.verification import verify_processed_job


def settings_for(output_root: Path) -> PreprocessingSettings:
    return PreprocessingSettings(
        output_root=output_root,
        batch_size=4,
        num_workers=0,
        resume=False,
        progress_every=1,
    )


def cadica_job(cadica_root: Path) -> dict:
    return {
        "key": "CADICA",
        "dataset_name": "CADICA",
        "dataset_key": "CADICA",
        "task": None,
        "config": {"type": "cadica", "root": str(cadica_root)},
    }


def arcade_job(arcade_root: Path, task: str) -> dict:
    return {
        "key": f"ARCADE_{task}",
        "dataset_name": "ARCADE",
        "dataset_key": f"ARCADE/{task}",
        "task": task,
        "config": {
            "type": "arcade",
            "root": str(arcade_root),
            "task": task,
            "splits": ["train"],
        },
    }


def test_cadica_direct_bbox_severity_and_identity_checks(cadica_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    selected = {
        "p1/v1/p1_v1_00001",
        "p1/v1/p1_v1_00002",
        "p1/v2/p1_v2_00001",
        "p2/v1/p2_v1_00001",
        "p4/v1/p4_v1_00001",
    }
    preprocessor = DatasetPreprocessor(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="CADICA",
        settings=settings_for(output_root),
    )
    preprocessor.process(sample_ids=selected)

    report = verify_processed_job(
        cadica_job(cadica_root),
        {"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        output_root,
    )
    assert report["valid"] is True
    assert report["bbox_files_checked"] == 4
    assert report["bbox_annotations_checked"] == 3
    assert report["video_labels_checked"] == 5
    assert report["patient_video_ids_checked"] == 5
    assert report["severity_label_counts"] == {"lesion": 4, "nonlesion": 1}
    assert report["bbox_category_counts"] == {"p0_20": 2, "p1_20": 1}


def test_cadica_verification_detects_tampered_bbox_file(cadica_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    selected = {"p1/v1/p1_v1_00001"}
    DatasetPreprocessor(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="CADICA",
        settings=settings_for(output_root),
    ).process(sample_ids=selected)

    index_path = output_root / "CADICA" / "metadata" / "preprocessing_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["records"][0]["annotations"][0]["bbox"][0] += 1
    index_path.write_text(json.dumps(index), encoding="utf-8")

    report = verify_processed_job(
        cadica_job(cadica_root),
        {"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        output_root,
    )
    assert report["valid"] is False
    assert report["annotation_mismatches"] >= 1
    assert any("CADICA bbox annotation mismatch" in issue for issue in report["issues"])


def test_arcade_polygon_and_bbox_verification(arcade_root: Path, tmp_path: Path):
    for task, expected_annotations, expected_categories in [
        ("stenosis", 1, 1),
        ("syntax", 2, 3),
    ]:
        output_root = tmp_path / f"processed_{task}"
        job = arcade_job(arcade_root, task)
        DatasetPreprocessor(
            "ARCADE",
            job["config"],
            pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
            dataset_key=job["dataset_key"],
            settings=settings_for(output_root),
        ).process()
        report = verify_processed_job(
            job,
            {"data": {"splits_dir": str(tmp_path / "missing_splits")}},
            output_root,
        )
        assert report["valid"] is True
        assert report["coco_images_checked"] == 2
        assert report["coco_annotations_checked"] == expected_annotations
        assert report["coco_polygons_checked"] == expected_annotations
        assert report["coco_bboxes_checked"] == expected_annotations
        assert report["categories_checked"] == expected_categories


def test_arcade_verification_detects_tampered_polygon_and_bbox(arcade_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    job = arcade_job(arcade_root, "stenosis")
    DatasetPreprocessor(
        "ARCADE",
        job["config"],
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key=job["dataset_key"],
        settings=settings_for(output_root),
    ).process()

    annotation_path = output_root / "ARCADE" / "stenosis" / "annotations" / "train.json"
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    payload["annotations"][0]["segmentation"][0][0] += 1
    payload["annotations"][0]["bbox"][0] += 1
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")

    report = verify_processed_job(
        job,
        {"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        output_root,
    )
    assert report["valid"] is False
    assert any("field 'segmentation' changed" in issue for issue in report["issues"])
    assert any("field 'bbox' changed" in issue for issue in report["issues"])
