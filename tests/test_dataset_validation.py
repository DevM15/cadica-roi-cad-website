"""Tests for dataset validation reporting."""

from __future__ import annotations

from pathlib import Path

from src.data.dataset_validator import (
    render_markdown_report,
    validate_all_datasets,
    validate_dataset,
)


def test_validate_cadica_synthetic(cadica_root: Path):
    report = validate_dataset(
        "CADICA",
        {"type": "cadica", "root": str(cadica_root)},
        full_decode=False,
    )
    assert report["available"] is True
    assert report["patients"] == 4
    assert report["video_sequences"] == 7  # 6 selected + 1 nonselected
    assert report["images_total"] == 11
    assert report["image_dimensions"] == {"32x24": 10}
    assert report["image_formats"] == {"PNG": 10}
    assert report["lesion_annotation_count"] == 3
    assert report["vessel_mask_count"] == 0
    assert "vessel_masks" in report["missing_annotations"]
    assert "stenosis_masks" in report["missing_annotations"]
    assert report["corrupted_images"]["count"] == 1
    assert report["corrupted_images"]["method"] == "header_probe"
    assert report["severity_labels"]["video_level"] == {"lesion": 4, "nonlesion": 2}
    assert report["severity_labels"]["per_lesion_percentage"] is None
    assert report["missing_files"]["count"] == 3  # 1 missing image + 2 missing annotations
    assert report["dataset_specific"]["metadata"]["available"] is True
    assert report["dataset_specific"]["metadata"]["patients"] == 4
    assert any("lesion_bboxes_per_keyframe" in item for item in report["annotation_types"])


def test_validate_arcade_synthetic(arcade_root: Path):
    report = validate_dataset(
        "ARCADE",
        {"type": "arcade", "root": str(arcade_root), "task": "stenosis", "splits": ["train"]},
        full_decode=False,
    )
    assert report["available"] is True
    assert report["images_total"] == 3
    assert report["video_sequences"] == 0
    assert report["patients"] is None
    assert report["lesion_annotation_count"] == 1
    assert report["image_dimensions"] == {"32x24": 2}
    assert "stenosis_polygon_segmentation" in report["annotation_types"]
    assert "patient_identifiers" in report["missing_annotations"]
    assert "numeric_severity_labels" in report["missing_annotations"]
    assert report["severity_labels"]["available"] is False
    assert report["missing_files"]["count"] == 1
    assert report["dataset_specific"]["patient_identifiers_available"] is False


def test_validate_missing_csh_and_unavailable_dataset(tmp_path: Path):
    report = validate_dataset(
        "CSH",
        {"type": "csh", "root": str(tmp_path / "missing_csh")},
    )
    assert report["available"] is False
    assert report["images_total"] == 0
    assert report["missing_annotations"]
    assert report["issues"]["by_kind"] == {"dataset_unavailable": 1}

    cadica_missing = validate_dataset(
        "CADICA",
        {"type": "cadica", "root": str(tmp_path / "missing_cadica")},
    )
    assert cadica_missing["available"] is False


def test_validate_all_and_markdown(cadica_root: Path, arcade_root: Path, tmp_path: Path):
    dataset_config = {
        "datasets": {
            "CADICA": {"type": "cadica", "root": str(cadica_root)},
            "ARCADE": {
                "type": "arcade",
                "root": str(arcade_root),
                "task": "stenosis",
                "splits": ["train"],
            },
            "CSH": {"type": "csh", "root": str(tmp_path / "missing_csh")},
        }
    }
    reports = validate_all_datasets(dataset_config)
    assert set(reports) == {"CADICA", "ARCADE", "CSH"}
    markdown = render_markdown_report(reports)
    assert "# Dataset Validation Report" in markdown
    assert "## CADICA" in markdown
    assert "## ARCADE" in markdown
    assert "## CSH" in markdown
