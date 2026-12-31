"""Tests for leakage-free, reproducible dataset splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.dataset_loader import Sample
from src.data.split_generator import (
    SplitError,
    generate_split,
    split_samples,
    verify_split_manifest,
)


def make_samples(n_patients: int = 10, videos_per_patient: int = 2, frames_per_video: int = 3) -> list[Sample]:
    samples: list[Sample] = []
    for patient_index in range(1, n_patients + 1):
        patient_id = f"p{patient_index}"
        for video_index in range(1, videos_per_patient + 1):
            video_id = f"{patient_id}/v{video_index}"
            for frame_index in range(1, frames_per_video + 1):
                sample_id = f"{video_id}/{patient_id}_v{video_index}_{frame_index:05d}"
                samples.append(
                    Sample(
                        dataset="SYNTHETIC",
                        sample_id=sample_id,
                        image_path=f"images/{sample_id}.png",
                        patient_id=patient_id,
                        video_id=video_id,
                        frame_id=f"{patient_id}_v{video_index}_{frame_index:05d}",
                        labels={"video_label": "lesion" if video_index == 1 else "nonlesion"},
                    )
                )
    return samples


def test_patient_level_split_has_no_leakage():
    samples = make_samples(n_patients=10, videos_per_patient=2, frames_per_video=3)
    manifest = split_samples(samples, group_by="patient", test_ratio=0.2, seed=42, dataset="SYNTH")

    assert manifest["num_samples"] == 60
    assert manifest["num_groups"] == 10
    assert manifest["num_test_groups"] == 2
    assert manifest["num_train_groups"] == 8
    assert set(manifest["train_groups"]).isdisjoint(manifest["test_groups"])
    assert manifest["integrity"]["leakage_detected"] is False
    assert manifest["integrity"]["group_overlap"] == []

    train_patients = {entry["group_id"] for entry in manifest["splits"]["train"]}
    test_patients = {entry["group_id"] for entry in manifest["splits"]["test"]}
    assert train_patients.isdisjoint(test_patients)
    # Every sample of a patient lives in exactly one split (no frame-level split)
    for patient_id in train_patients:
        assert all(entry["group_id"] == patient_id for entry in manifest["splits"]["train"] if entry["patient_id"] == patient_id)
    assert all(sample.split in {"train", "test"} for sample in samples)

    verification = verify_split_manifest(manifest)
    assert verification["valid"] is True
    assert verification["issues"] == []


def test_video_level_split_keeps_videos_intact():
    samples = make_samples(n_patients=5, videos_per_patient=3, frames_per_video=2)
    manifest = split_samples(samples, group_by="video", test_ratio=0.3, seed=7, dataset="SYNTH")
    assert manifest["num_groups"] == 15
    assert manifest["num_test_groups"] == 4  # round(15 * 0.3)
    train_videos = {entry["group_id"] for entry in manifest["splits"]["train"]}
    test_videos = {entry["group_id"] for entry in manifest["splits"]["test"]}
    assert train_videos.isdisjoint(test_videos)
    by_video: dict[str, set[str]] = {}
    for split_name in ["train", "test"]:
        for entry in manifest["splits"][split_name]:
            by_video.setdefault(entry["group_id"], set()).add(split_name)
    assert all(len(splits) == 1 for splits in by_video.values())
    assert verify_split_manifest(manifest)["valid"] is True


def test_split_is_reproducible():
    samples_a = make_samples(n_patients=20, videos_per_patient=1, frames_per_video=2)
    samples_b = make_samples(n_patients=20, videos_per_patient=1, frames_per_video=2)
    first = split_samples(samples_a, group_by="patient", test_ratio=0.2, seed=123, dataset="SYNTH")
    second = split_samples(samples_b, group_by="patient", test_ratio=0.2, seed=123, dataset="SYNTH")
    assert first["train_groups"] == second["train_groups"]
    assert first["test_groups"] == second["test_groups"]
    assert first["splits"]["train"] == second["splits"]["train"]
    assert first["splits"]["test"] == second["splits"]["test"]

    different_seed = split_samples(
        make_samples(n_patients=20, videos_per_patient=1, frames_per_video=2),
        group_by="patient",
        test_ratio=0.2,
        seed=999,
        dataset="SYNTH",
    )
    assert (different_seed["train_groups"], different_seed["test_groups"]) != (
        first["train_groups"],
        first["test_groups"],
    )


def test_missing_patient_ids_raise_instead_of_frame_level_fallback():
    samples = make_samples(n_patients=4, videos_per_patient=1, frames_per_video=2)
    samples[0].patient_id = None
    samples[1].patient_id = None
    with pytest.raises(SplitError, match="Refusing to fall back"):
        split_samples(samples, group_by="patient", test_ratio=0.5, seed=42)

    samples = make_samples(n_patients=4, videos_per_patient=1, frames_per_video=2)
    samples[0].video_id = None
    with pytest.raises(SplitError, match="group identifier"):
        split_samples(samples, group_by="video", test_ratio=0.5, seed=42)


def test_explicit_image_level_grouping_works_for_imageless_id_datasets():
    samples = make_samples(n_patients=3, videos_per_patient=1, frames_per_video=2)
    for sample in samples:
        sample.patient_id = None
        sample.video_id = None
    manifest = split_samples(samples, group_by="image", test_ratio=0.5, seed=42, dataset="IMG")
    assert manifest["num_groups"] == 6
    assert manifest["num_test_groups"] == 3
    assert verify_split_manifest(manifest)["valid"] is True


def test_split_errors_for_invalid_inputs():
    with pytest.raises(SplitError):
        split_samples([], group_by="patient")
    with pytest.raises(SplitError):
        split_samples(make_samples(n_patients=2, videos_per_patient=1, frames_per_video=1), group_by="patient", test_ratio=0.0)
    with pytest.raises(SplitError):
        split_samples(make_samples(n_patients=2, videos_per_patient=1, frames_per_video=1), group_by="unknown")
    single_patient = make_samples(n_patients=1, videos_per_patient=1, frames_per_video=2)
    with pytest.raises(SplitError, match="at least 2"):
        split_samples(single_patient, group_by="patient", test_ratio=0.2)


def test_verify_detects_tampered_manifest():
    samples = make_samples(n_patients=4, videos_per_patient=1, frames_per_video=1)
    manifest = split_samples(samples, group_by="patient", test_ratio=0.5, seed=1, dataset="SYNTH")
    assert verify_split_manifest(manifest)["valid"] is True

    # Duplicate a test sample into train to simulate leakage
    leaked = dict(manifest["splits"]["test"][0])
    manifest["splits"]["train"].append(leaked)
    result = verify_split_manifest(manifest)
    assert result["valid"] is False
    assert any("Group overlap" in issue for issue in result["issues"])


def test_generate_split_cadica_end_to_end_and_reproducible(cadica_root: Path, tmp_path: Path):
    config = {
        "type": "cadica",
        "root": str(cadica_root),
        "split": {"group_by": "patient", "test_ratio": 0.25, "require_group_ids": True},
    }
    out_dir_one = tmp_path / "splits_one"
    manifest_one, paths_one = generate_split("CADICA", config, seed=42, out_dir=out_dir_one)

    assert manifest_one["group_by"] == "patient"
    assert manifest_one["num_groups"] == 4
    assert manifest_one["num_test_groups"] == 1
    assert set(manifest_one["train_groups"]).isdisjoint(manifest_one["test_groups"])
    assert manifest_one["integrity"]["leakage_detected"] is False
    assert paths_one["combined"].is_file()
    assert paths_one["train"].is_file()
    assert paths_one["test"].is_file()

    combined = json.loads(paths_one["combined"].read_text(encoding="utf-8"))
    assert verify_split_manifest(combined)["valid"] is True
    train_payload = json.loads(paths_one["train"].read_text(encoding="utf-8"))
    test_payload = json.loads(paths_one["test"].read_text(encoding="utf-8"))
    assert train_payload["split"] == "train"
    assert test_payload["split"] == "test"
    assert {entry["sample_id"] for entry in train_payload["samples"]}.isdisjoint(
        {entry["sample_id"] for entry in test_payload["samples"]}
    )
    assert set(train_payload["groups"]).isdisjoint(set(test_payload["groups"]))

    out_dir_two = tmp_path / "splits_two"
    manifest_two, paths_two = generate_split("CADICA", config, seed=42, out_dir=out_dir_two)
    assert manifest_one["splits"] == manifest_two["splits"]
    assert paths_one["combined"].read_text(encoding="utf-8") == paths_two["combined"].read_text(encoding="utf-8")
