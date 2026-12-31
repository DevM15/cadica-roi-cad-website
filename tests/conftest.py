"""Shared fixtures: synthetic CADICA/ARCADE datasets for offline tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def write_png(path: Path, size: tuple[int, int] = (32, 24)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.zeros((size[1], size[0]), dtype=np.uint8)
    array[4:10, 4:10] = 255
    Image.fromarray(array, mode="L").save(path)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_cadica_root(base: Path) -> Path:
    root = base / "CADICA"
    selected = root / "selectedVideos"
    nonselected = root / "nonselectedVideos"

    def make_selected(patient: str, video: str, frame_stems: list[str], selected_stems: list[str], boxes: dict[str, str] | None = None, lesion: bool = True) -> None:
        patient_dir = selected / patient
        video_dir = patient_dir / video
        for stem in frame_stems:
            write_png(video_dir / "input" / f"{stem}.png")
        write_text(video_dir / f"{patient}_{video}_selectedFrames.txt", "\n".join(selected_stems) + "\n")
        if lesion:
            lesion_file = patient_dir / "lesionVideos.txt"
            existing = lesion_file.read_text(encoding="utf-8") if lesion_file.exists() else ""
            if f"{video}\n" not in existing and video not in existing.split():
                write_text(lesion_file, existing + f"{video}\n")
            for stem, content in (boxes or {}).items():
                write_text(video_dir / "groundtruth" / f"{stem}.txt", content)
        else:
            nonlesion_file = patient_dir / "nonlesionVideos.txt"
            existing = nonlesion_file.read_text(encoding="utf-8") if nonlesion_file.exists() else ""
            if f"{video}\n" not in existing and video not in existing.split():
                write_text(nonlesion_file, existing + f"{video}\n")

    # p1: lesion video with two keyframes (one boxed, one empty), plus a nonlesion video
    make_selected(
        "p1",
        "v1",
        ["p1_v1_00001", "p1_v1_00002", "p1_v1_00003"],
        ["p1_v1_00001", "p1_v1_00002"],
        boxes={"p1_v1_00001": "5 6 10 12 p0_20\n", "p1_v1_00002": ""},
        lesion=True,
    )
    make_selected("p1", "v2", ["p1_v2_00001"], ["p1_v2_00001"], lesion=False)

    # p2: lesion video with missing image reference + an extra lesion video missing annotation file
    make_selected("p2", "v1", ["p2_v1_00001"], ["p2_v1_00001"], boxes={"p2_v1_00001": "1 2 8 9 p1_20\n"})
    make_selected("p2", "v3", ["p2_v3_00001"], ["p2_v3_00001", "p2_v3_00002"], boxes={})

    # p3: nonlesion video + corrupted file in input folder
    make_selected("p3", "v1", ["p3_v1_00001"], ["p3_v1_00001"], lesion=False)
    corrupt_path = selected / "p3" / "v1" / "input" / "p3_v1_99999.png"
    corrupt_path.write_bytes(b"not-a-valid-png")

    # p4: lesion video with box
    make_selected("p4", "v1", ["p4_v1_00001"], ["p4_v1_00001"], boxes={"p4_v1_00001": "3 4 5 6 p0_20\n"})

    # NonselectedVideos: raw frames only
    nonselected_dir = nonselected / "p1" / "v9"
    write_png(nonselected_dir / "input" / "p1_v9_00001.png")
    write_png(nonselected_dir / "input" / "p1_v9_00002.png")

    # Clinical metadata
    metadata_rows = [
        {"Patient ID": 1, "Age (years)": 55, "Sex": "M", "Maximum degree of the coronary artery involvement": ">70%"},
        {"Patient ID": 2, "Age (years)": 42, "Sex": "F", "Maximum degree of the coronary artery involvement": "20-50%"},
        {"Patient ID": 3, "Age (years)": 61, "Sex": "M", "Maximum degree of the coronary artery involvement": "<20%"},
        {"Patient ID": 4, "Age (years)": 70, "Sex": "F", "Maximum degree of the coronary artery involvement": ">70%"},
    ]
    try:
        import pandas as pd

        pd.DataFrame(metadata_rows).to_excel(root / "metadata.xlsx", index=False)
    except Exception:
        pass
    return root


def build_arcade_root(base: Path) -> Path:
    root = base / "arcade"
    split_dir = root / "stenosis" / "train"
    write_png(split_dir / "images" / "1.png")
    write_png(split_dir / "images" / "2.png")
    write_text(split_dir / "images" / ".keep", "")
    coco = {
        "images": [
            {"id": 1, "width": 32, "height": 24, "file_name": "1.png"},
            {"id": 2, "width": 32, "height": 24, "file_name": "2.png"},
            {"id": 3, "width": 32, "height": 24, "file_name": "3.png"},
        ],
        "annotations": [
            {
                "id": 10,
                "image_id": 1,
                "category_id": 26,
                "segmentation": [[4.0, 4.0, 10.0, 4.0, 10.0, 10.0, 4.0, 10.0]],
                "area": 36.0,
                "bbox": [4.0, 4.0, 6.0, 6.0],
                "iscrowd": 0,
                "attributes": {"occluded": False},
            }
        ],
        "categories": [{"id": 26, "name": "stenosis", "supercategory": ""}],
    }
    write_text(split_dir / "annotations" / "train.json", json.dumps(coco))

    syntax_dir = root / "syntax" / "train"
    write_png(syntax_dir / "images" / "1.png")
    write_png(syntax_dir / "images" / "2.png")
    syntax_coco = {
        "images": [
            {"id": 1, "width": 32, "height": 24, "file_name": "1.png"},
            {"id": 2, "width": 32, "height": 24, "file_name": "2.png"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [[3.0, 3.0, 12.0, 3.0, 12.0, 9.0, 3.0, 9.0]],
                "area": 54.0,
                "bbox": [3.0, 3.0, 9.0, 6.0],
                "iscrowd": 0,
                "attributes": {},
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "segmentation": [[12.0, 3.0, 20.0, 3.0, 20.0, 10.0, 12.0, 10.0]],
                "area": 56.0,
                "bbox": [12.0, 3.0, 8.0, 7.0],
                "iscrowd": 0,
                "attributes": {},
            },
        ],
        "categories": [
            {"id": 1, "name": "1", "supercategory": ""},
            {"id": 2, "name": "2", "supercategory": ""},
            {"id": 3, "name": "3", "supercategory": ""},
        ],
    }
    write_text(syntax_dir / "annotations" / "train.json", json.dumps(syntax_coco))
    return root


@pytest.fixture
def cadica_root(tmp_path: Path) -> Path:
    return build_cadica_root(tmp_path)


@pytest.fixture
def arcade_root(tmp_path: Path) -> Path:
    return build_arcade_root(tmp_path)


@pytest.fixture
def screening_processed_dataset(tmp_path: Path) -> dict:
    """Tiny Step 2 processed CADICA index for screening tests (32x32 images)."""
    processed_root = tmp_path / "processed"
    index_path = processed_root / "CADICA" / "metadata" / "preprocessing_index.json"
    split_manifest = tmp_path / "CADICA_split.json"
    records = []
    manifest_splits = {"train": [], "test": []}
    patients = [("p1", "train"), ("p2", "train"), ("p3", "train"), ("p4", "test")]
    for patient_index, (patient_id, split) in enumerate(patients):
        for sample_index, label in enumerate(["lesion", "nonlesion"]):
            video_id = f"{patient_id}/v{sample_index + 1}"
            frame_id = f"{patient_id}_v{sample_index + 1}_{sample_index + 1:05d}"
            sample_id = f"{video_id}/{frame_id}"
            relative = f"CADICA/images/{patient_id}/v{sample_index + 1}/{frame_id}.png"
            image_path = processed_root / relative
            write_png(image_path, size=(32, 32))
            records.append(
                {
                    "sample_id": sample_id,
                    "dataset": "CADICA",
                    "task": None,
                    "patient_id": patient_id,
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "split": split,
                    "processed_relpath": relative,
                    "labels": {
                        "video_label": label,
                        "has_lesion_annotations": label == "lesion",
                    },
                    "extra": {"patient_index": patient_index, "sample_index": sample_index},
                }
            )
            manifest_splits[split].append({"sample_id": sample_id})
    write_text(
        index_path,
        json.dumps(
            {"dataset": "CADICA", "records": records, "config_fingerprint": "test-fingerprint"},
            indent=2,
        ),
    )
    write_text(
        split_manifest,
        json.dumps(
            {
                "dataset": "CADICA",
                "seed": 42,
                "test_ratio": 0.2,
                "group_by": "patient",
                "splits": {
                    "train": [
                        {"sample_id": entry["sample_id"], "group_id": entry["sample_id"].split("/")[0]}
                        for entry in manifest_splits["train"]
                    ],
                    "test": [
                        {"sample_id": entry["sample_id"], "group_id": entry["sample_id"].split("/")[0]}
                        for entry in manifest_splits["test"]
                    ],
                },
            },
            indent=2,
        ),
    )
    dataset_config = {
        "processed": {"root": str(processed_root)},
        "screening": {
            "label_scheme": "cadica_video_lesion",
            "validation_fraction": 0.34,
            "sources": {
                "CADICA": {
                    "enabled": True,
                    "processed_index": str(index_path),
                    "split_manifest": str(split_manifest),
                    "processed_root": str(processed_root),
                    "label_field": "video_label",
                    "label_mapping": {"nonlesion": 0, "lesion": 1},
                },
                "ARCADE": {
                    "enabled": False,
                    "reason": "ARCADE has segmentation annotations but no genuine screening labels.",
                },
                "CSH": {"enabled": False, "reason": "CSH absent."},
            },
        },
    }
    model_config = {
        "stages": {
            "screening": {
                "model_name": "swin_tiny_patch4_window7_224",
                "image_size": [32, 32],
                "in_chans": 1,
                "classes": ["nonlesion", "lesion"],
                "num_classes": 2,
                "pretrained": False,
                "drop_rate": 0.0,
                "attn_drop_rate": 0.0,
                "drop_path_rate": 0.0,
                "head": {"dropout": 0.0, "hidden_dim": None},
            }
        }
    }
    training_config = {
        "seed": 42,
        "screening": {
            "seed": 42,
            "batch_size": 2,
            "num_workers": 0,
            "epochs": 2,
            "optimizer": "adamw",
            "learning_rate": 0.0001,
            "weight_decay": 0.0,
            "momentum": 0.9,
            "scheduler": {"name": "cosine", "eta_min": 0.0},
            "mixed_precision": False,
            "grad_clip_norm": None,
            "checkpoint_dir": str(tmp_path / "outputs" / "screening" / "checkpoints"),
            "report_dir": str(tmp_path / "outputs" / "screening" / "reports"),
            "prediction_dir": str(tmp_path / "outputs" / "screening" / "predictions"),
            "log_dir": str(tmp_path / "logs" / "screening"),
            "resume_from": None,
            "save_every_epochs": 1,
            "best_metric": "val_loss",
            "early_stopping_patience": None,
            "pin_memory": False,
            "class_weights": None,
            "device": "cpu",
            "positive_class": "lesion",
            "validation_fraction": 0.34,
            "transform": {"normalize": True, "mean": [0.5], "std": [0.5]},
        },
    }
    pipeline_config = {
        "data": {"processed_dir": str(processed_root), "splits_dir": str(tmp_path / "splits")},
        "preprocessing": {
            "output": {"output_root": str(processed_root)},
            "fse": {
                "kernel_size": [15, 5],
                "sigma_xy": [2.0, 1.0],
                "cdf_equalization": True,
            },
            "augmentation": {"enabled": False},
        },
    }
    return {
        "processed_root": processed_root,
        "processed_index": index_path,
        "split_manifest": split_manifest,
        "records": records,
        "dataset_config": dataset_config,
        "model_config": model_config,
        "training_config": training_config,
        "pipeline_config": pipeline_config,
    }
