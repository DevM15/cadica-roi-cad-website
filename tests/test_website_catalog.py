"""Tests for the website demo catalog builder (synthetic data, no real dataset)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = PROJECT_ROOT / "scripts" / "build_website_catalog.py"
    spec = importlib.util.spec_from_file_location("build_website_catalog_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_png(path: Path, size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=120).save(path)


def _sample(sample_id: str, patient: str, video: str, split: str, label: str) -> SimpleNamespace:
    return SimpleNamespace(
        sample_id=sample_id,
        patient_id=patient,
        video_id=video,
        split=split,
        label_name=label,
    )


def test_severity_labels_cover_all_categories():
    module = _load_module()
    assert set(module.SEVERITY_LABELS) == {
        "p0_20",
        "p20_50",
        "p50_70",
        "p70_90",
        "p90_98",
        "p99",
        "p100",
    }
    assert module.SEVERITY_LABELS["p50_70"] == "50–70%"


def test_build_catalog_writes_samples_json_and_csv(tmp_path, monkeypatch):
    module = _load_module()
    raw = tmp_path / "raw"
    records = []
    samples = []
    lesion_categories = ["p0_20", "p50_70", "p100", "p0_20"]
    for index, category in enumerate(lesion_categories, start=1):
        sid = f"p{index}/v1/p{index}_v1_00001"
        image = raw / f"l{index}.png"
        _write_png(image)
        records.append(
            {
                "sample_id": sid,
                "patient_id": f"p{index}",
                "video_id": f"p{index}/v1",
                "source_image_path": str(image),
                "annotations": [
                    {"bbox": [10, 12, 20, 22], "category": category, "kind": "bbox"},
                    {"bbox": [40, 40, 8, 8], "category": "p0_20", "kind": "bbox"},
                ],
            }
        )
        samples.append(_sample(sid, f"p{index}", f"p{index}/v1", "test", "lesion"))
    for index in range(1, 4):
        sid = f"n{index}/v1/n{index}_v1_00001"
        image = raw / f"n{index}.png"
        _write_png(image)
        records.append(
            {
                "sample_id": sid,
                "patient_id": f"n{index}",
                "video_id": f"n{index}/v1",
                "source_image_path": str(image),
                "annotations": [],
            }
        )
        samples.append(
            _sample(sid, f"n{index}", f"n{index}/v1", "val" if index < 3 else "test", "nonlesion")
        )
    # train sample must be excluded from the demo catalog
    train_image = raw / "t1.png"
    _write_png(train_image)
    records.append(
        {
            "sample_id": "p99/v1/p99_v1_00001",
            "patient_id": "p99",
            "video_id": "p99/v1",
            "source_image_path": str(train_image),
            "annotations": [{"bbox": [1, 1, 2, 2], "category": "p0_20"}],
        }
    )
    samples.append(_sample("p99/v1/p99_v1_00001", "p99", "p99/v1", "train", "lesion"))

    index_path = tmp_path / "index.json"
    index_path.write_text(json.dumps({"records": records}), encoding="utf-8")

    class FakeBundle:
        pass

    bundle = FakeBundle()
    bundle.samples = samples
    monkeypatch.setattr(module, "load_dataset_config", lambda: {})
    monkeypatch.setattr(module, "load_config", lambda _name: {})
    monkeypatch.setattr(module, "build_screening_bundle_from_configs", lambda *a, **k: bundle)

    out_dir = tmp_path / "website_data"
    catalog = module.build_catalog(
        index_path,
        output_dir=out_dir,
        lesion_count=3,
        nonlesion_count=2,
        seed=7,
        splits=("val", "test"),
    )

    assert len(catalog["samples"]) == 5
    assert catalog["dataset"] == "CADICA"
    assert "not a medical diagnosis" in catalog["notice"]
    labels = [s["ground_truth"]["label"] for s in catalog["samples"]]
    assert labels.count("lesion") == 3
    assert labels.count("nonlesion") == 2
    assert all(s["split"] in {"val", "test"} for s in catalog["samples"])

    for sample in catalog["samples"]:
        assert (out_dir / sample["image_file"]).is_file()
        assert sample["image_url"] == f"/api/samples/{sample['id']}/image"
        assert sample["image_width"] == 64 and sample["image_height"] == 48
        for annotation in sample["ground_truth"]["annotations"]:
            assert annotation["severity"] == module.SEVERITY_LABELS[annotation["category"]]

    lesion_samples = [s for s in catalog["samples"] if s["ground_truth"]["label"] == "lesion"]
    assert any(
        a["severity"] == "0–20%" for s in lesion_samples for a in s["ground_truth"]["annotations"]
    )

    written = json.loads((out_dir / "catalog.json").read_text(encoding="utf-8"))
    assert written["selection"]["total"] == 5
    assert (out_dir / "samples_summary.csv").is_file()
    assert len(list((out_dir / "samples").glob("*.png"))) == 5


def test_build_catalog_fails_loudly_on_missing_source_image(tmp_path, monkeypatch):
    module = _load_module()
    sid = "p1/v1/p1_v1_00001"
    index_path = tmp_path / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "sample_id": sid,
                        "patient_id": "p1",
                        "video_id": "p1/v1",
                        "source_image_path": str(tmp_path / "does_not_exist.png"),
                        "annotations": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    class FakeBundle:
        pass

    bundle = FakeBundle()
    bundle.samples = [_sample(sid, "p1", "p1/v1", "test", "nonlesion")]
    monkeypatch.setattr(module, "load_dataset_config", lambda: {})
    monkeypatch.setattr(module, "load_config", lambda _name: {})
    monkeypatch.setattr(module, "build_screening_bundle_from_configs", lambda *a, **k: bundle)

    with pytest.raises(SystemExit):
        module.build_catalog(index_path, output_dir=tmp_path / "out", lesion_count=1, nonlesion_count=1)
