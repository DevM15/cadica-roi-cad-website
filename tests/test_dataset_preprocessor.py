"""Tests for resumable dataset preprocessing and annotation preservation."""

from __future__ import annotations

import json
from pathlib import Path

from src.preprocessing.dataset_preprocessor import (
    DatasetPreprocessor,
    PreprocessingSettings,
    build_preprocessing_jobs,
)
from src.preprocessing.fse import FSEConfig
from src.preprocessing.pipeline import probe_image


def make_settings(output_root: Path, **overrides) -> PreprocessingSettings:
    values = {
        "output_root": output_root,
        "batch_size": 2,
        "num_workers": 0,
        "resume": True,
        "progress_every": 1,
    }
    values.update(overrides)
    return PreprocessingSettings(**values)


def test_cadica_preprocessing_preserves_annotations_and_ids(cadica_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    settings = make_settings(output_root)
    preprocessor = DatasetPreprocessor(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="CADICA",
        settings=settings,
    )
    summary = preprocessor.process()

    assert summary["requested_targets"] == 8
    assert summary["processed_this_run"] == 7
    assert summary["failed_this_run"] == 1
    assert summary["indexed_records"] == 7
    assert summary["annotation_boxes"] == 3
    assert summary["annotation_polygons"] == 0
    assert summary["clinical_metadata_path"] is not None
    assert Path(summary["clinical_metadata_path"]).is_file()

    index = json.loads(Path(summary["index_path"]).read_text(encoding="utf-8"))
    records = {record["sample_id"]: record for record in index["records"]}
    record = records["p1/v1/p1_v1_00001"]
    assert record["patient_id"] == "p1"
    assert record["video_id"] == "p1/v1"
    assert record["frame_id"] == "p1_v1_00001"
    assert record["labels"]["video_label"] == "lesion"
    assert record["annotations"] == [
        {
            "kind": "bbox",
            "category": "p0_20",
            "bbox": [5.0, 6.0, 10.0, 12.0],
            "segmentation": None,
            "area": None,
            "attributes": {},
        }
    ]
    processed_path = output_root / record["processed_relpath"]
    assert processed_path.is_file()
    info = probe_image(processed_path)
    assert (info["width"], info["height"]) == (32, 24)
    assert record["processed_image"]["width"] == 32

    # Missing source image is reported, not silently discarded
    assert summary["failed_this_run"] == 1
    assert summary["failures"][0]["sample_id"] == "p2/v3/p2_v3_00002"
    assert "ImageLoadError" in summary["failures"][0]["error"]


def test_preprocessing_is_resumable(cadica_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    settings = make_settings(output_root)
    preprocessor = DatasetPreprocessor(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="CADICA",
        settings=settings,
    )
    first = preprocessor.process()
    assert first["processed_this_run"] == 7

    second = preprocessor.process()
    assert second["processed_this_run"] == 0
    assert second["skipped_existing"] == 7
    assert second["failed_this_run"] == 1
    assert second["indexed_records"] == 7
    assert Path(second["index_path"]).is_file()

    third = preprocessor.process(resume=False)
    assert third["processed_this_run"] == 7
    assert third["skipped_existing"] == 0


def test_config_change_invalidates_resume_and_reprocesses(cadica_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    first = DatasetPreprocessor(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="CADICA",
        settings=make_settings(output_root),
    ).process()
    assert first["processed_this_run"] == 7

    changed_settings = make_settings(
        output_root,
        fse=FSEConfig(kernel_size=(5, 5), sigma_x=1.0, sigma_y=1.0),
    )
    second = DatasetPreprocessor(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="CADICA",
        settings=changed_settings,
    ).process()
    assert second["processed_this_run"] == 7
    assert second["skipped_existing"] == 0
    assert second["config_fingerprint"] != first["config_fingerprint"]


def test_arcade_stenosis_annotation_preservation(arcade_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    settings = make_settings(output_root)
    preprocessor = DatasetPreprocessor(
        "ARCADE",
        {
            "type": "arcade",
            "root": str(arcade_root),
            "task": "stenosis",
            "splits": ["train"],
        },
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="ARCADE/stenosis",
        settings=settings,
    )
    summary = preprocessor.process()
    assert summary["requested_targets"] == 3
    assert summary["processed_this_run"] == 2
    assert summary["failed_this_run"] == 1
    assert summary["indexed_records"] == 2
    assert summary["annotation_boxes"] == 1
    assert summary["annotation_polygons"] == 1
    assert len(summary["annotation_files"]) == 1

    source_json = json.loads(
        (arcade_root / "stenosis" / "train" / "annotations" / "train.json").read_text(
            encoding="utf-8"
        )
    )
    processed_json = json.loads(Path(summary["annotation_files"][0]).read_text(encoding="utf-8"))
    assert processed_json["categories"] == source_json["categories"]
    assert len(processed_json["images"]) == 2
    assert len(processed_json["annotations"]) == 1
    assert processed_json["annotations"][0] == source_json["annotations"][0]
    assert processed_json["images"][0]["file_name"].startswith("images/train/")
    assert (Path(summary["output_dir"]) / processed_json["images"][0]["file_name"]).is_file()

    index = json.loads(Path(summary["index_path"]).read_text(encoding="utf-8"))
    by_id = {record["sample_id"]: record for record in index["records"]}
    record = by_id["stenosis/train/1"]
    assert record["extra"]["image_id"] == 1
    assert record["annotations"][0]["category"] == "stenosis"
    assert record["annotations"][0]["segmentation"] == source_json["annotations"][0]["segmentation"]


def test_arcade_syntax_annotation_preservation(arcade_root: Path, tmp_path: Path):
    output_root = tmp_path / "processed"
    preprocessor = DatasetPreprocessor(
        "ARCADE",
        {
            "type": "arcade",
            "root": str(arcade_root),
            "task": "syntax",
            "splits": ["train"],
        },
        pipeline_config={"data": {"splits_dir": str(tmp_path / "missing_splits")}},
        dataset_key="ARCADE/syntax",
        settings=make_settings(output_root),
    )
    summary = preprocessor.process()
    assert summary["processed_this_run"] == 2
    assert summary["failed_this_run"] == 0
    assert summary["annotation_polygons"] == 2
    processed_json = json.loads(Path(summary["annotation_files"][0]).read_text(encoding="utf-8"))
    assert [category["name"] for category in processed_json["categories"]] == ["1", "2", "3"]
    assert len(processed_json["annotations"]) == 2
    assert {annotation["category_id"] for annotation in processed_json["annotations"]} == {1, 2}


def test_build_preprocessing_jobs_includes_arcade_tasks(arcade_root: Path, cadica_root: Path):
    config = {
        "datasets": {
            "CADICA": {
                "type": "cadica",
                "root": str(cadica_root),
                "processed_subdir": "CADICA",
                "enabled": True,
            },
            "ARCADE": {
                "type": "arcade",
                "root": str(arcade_root),
                "processed_subdir": "ARCADE",
                "tasks_available": ["stenosis", "syntax"],
                "enabled": True,
            },
            "CSH": {"type": "csh", "root": "missing", "enabled": False},
        }
    }
    jobs = build_preprocessing_jobs(config)
    assert [job["key"] for job in jobs] == ["CADICA", "ARCADE_stenosis", "ARCADE_syntax"]
    assert [job["dataset_key"] for job in jobs] == ["CADICA", "ARCADE/stenosis", "ARCADE/syntax"]
