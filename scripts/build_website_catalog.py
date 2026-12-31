#!/usr/bin/env python
"""Build the small demo sample catalog for the CADICA website.

Reads the Step 2 processed index + screening bundle split, copies a curated,
patient-level held-out subset of raw keyframes into website/data/samples, and
writes website/data/catalog.json (+ a small CSV summary).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from src.training.screening.setup import build_screening_bundle_from_configs
from src.utils.config import load_config, load_dataset_config

SEVERITY_LABELS = {
    "p0_20": "0–20%",
    "p20_50": "20–50%",
    "p50_70": "50–70%",
    "p70_90": "70–90%",
    "p90_98": "90–98%",
    "p99": "99%",
    "p100": "100%",
}

DISCLAIMER = (
    "CADICA research demo — not a medical diagnosis tool. "
    "Predictions come from a research model and have not been clinically validated."
)


def _categories(record: dict) -> list[str]:
    return [str(a.get("category")) for a in (record.get("annotations") or [])]


def select_samples(
    bundle_samples: list,
    records: dict[str, dict],
    lesion_count: int,
    nonlesion_count: int,
    seed: int,
) -> list:
    """Deterministic selection covering severity bands and distinct videos."""
    rng = random.Random(seed)

    def pick(pool: list, count: int, prefer_categories: bool) -> list:
        chosen: list = []
        used_ids: set[str] = set()
        used_videos: set[str] = set()
        used_patients: set[str] = set()

        def take(candidates: list, allow_duplicate_video: bool = False):
            order = list(candidates)
            rng.shuffle(order)
            # prefer unseen video then unseen patient
            order.sort(key=lambda s: (s.video_id in used_videos, s.patient_id in used_patients))
            for s in order:
                if s.sample_id in used_ids:
                    continue
                if not allow_duplicate_video and s.video_id in used_videos:
                    continue
                chosen.append(s)
                used_ids.add(s.sample_id)
                used_videos.add(s.video_id)
                used_patients.add(s.patient_id)
                return True
            return False

        if prefer_categories:
            for category in SEVERITY_LABELS:
                if len(chosen) >= count:
                    break
                candidates = [
                    s for s in pool
                    if category in _categories(records[s.sample_id])
                    and s.sample_id not in used_ids
                ]
                if not candidates:
                    continue
                before = len(chosen)
                take(candidates)
                if len(chosen) == before:
                    take(candidates, allow_duplicate_video=True)

        remaining = [s for s in pool if s.sample_id not in used_ids]
        while len(chosen) < count and remaining:
            if not take(remaining):
                take(remaining, allow_duplicate_video=True)
            remaining = [s for s in pool if s.sample_id not in used_ids]
            if not any(s.video_id not in used_videos for s in remaining):
                break
        # final fill allowing repeated videos
        remaining = [s for s in pool if s.sample_id not in used_ids]
        while len(chosen) < count and remaining:
            take(remaining, allow_duplicate_video=True)
            remaining = [s for s in pool if s.sample_id not in used_ids]
        return chosen

    lesion_pool = [s for s in bundle_samples if s.label_name == "lesion"]
    nonlesion_pool = [s for s in bundle_samples if s.label_name == "nonlesion"]
    lesion = pick(lesion_pool, lesion_count, prefer_categories=True)
    nonlesion = pick(nonlesion_pool, nonlesion_count, prefer_categories=False)
    return lesion + nonlesion


def build_catalog(
    index_path: Path,
    output_dir: Path = PROJECT_ROOT / "website" / "data",
    lesion_count: int = 12,
    nonlesion_count: int = 12,
    seed: int = 42,
    splits: tuple[str, ...] = ("val", "test"),
) -> dict:
    index_path = Path(index_path)
    if not index_path.is_file():
        raise SystemExit(f"Processed index not found: {index_path}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    records = {str(r["sample_id"]): r for r in payload.get("records", [])}

    dataset_config = load_dataset_config()
    model_config = load_config("model")
    training_config = load_config("training")
    pipeline_config = load_config("pipeline")
    bundle = build_screening_bundle_from_configs(
        dataset_config,
        model_config,
        training_config,
        pipeline_config=pipeline_config,
        source_name="CADICA",
    )
    pool = [s for s in bundle.samples if s.split in set(splits)]
    chosen = select_samples(pool, records, lesion_count, nonlesion_count, seed)
    if not chosen:
        raise SystemExit("No samples selected for the website catalog.")

    output_dir = Path(output_dir)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    for old in samples_dir.glob("*.png"):
        old.unlink()

    samples = []
    for position, sample in enumerate(chosen, start=1):
        record = records[sample.sample_id]
        source_path = Path(str(record.get("source_image_path", "")))
        if not source_path.is_file():
            raise SystemExit(f"Raw source image missing for {sample.sample_id}: {source_path}")
        sample_id = f"s{position:02d}"
        image_file = f"samples/{sample_id}.png"
        target = samples_dir / f"{sample_id}.png"
        shutil.copy2(source_path, target)
        with Image.open(target) as image:
            width, height = image.size

        annotations = []
        for annotation in record.get("annotations") or []:
            bbox = annotation.get("bbox") or []
            if len(bbox) != 4:
                continue
            category = str(annotation.get("category", ""))
            annotations.append(
                {
                    "bbox": [float(v) for v in bbox],
                    "category": category,
                    "severity": SEVERITY_LABELS.get(category, category),
                }
            )
        samples.append(
            {
                "id": sample_id,
                "source_sample_id": sample.sample_id,
                "patient_id": sample.patient_id,
                "video_id": sample.video_id,
                "split": sample.split,
                "image_file": image_file,
                "image_url": f"/api/samples/{sample_id}/image",
                "image_width": int(width),
                "image_height": int(height),
                "ground_truth": {
                    "label": sample.label_name,
                    "annotations": annotations,
                },
            }
        )

    catalog = {
        "dataset": "CADICA",
        "notice": DISCLAIMER,
        "license_note": (
            "CADICA (Mendeley Data, DOI 10.17632/p9bpx9ctcv.1) is published for research; "
            "confirm its license before publishing sample images."
        ),
        "selection": {
            "seed": int(seed),
            "splits": list(splits),
            "lesion_count": int(lesion_count),
            "nonlesion_count": int(nonlesion_count),
            "total": len(samples),
        },
        "samples": samples,
    }
    catalog_path = output_dir / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    csv_path = output_dir / "samples_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "patient_id", "video_id", "split", "label", "boxes", "categories"])
        for sample in samples:
            gt = sample["ground_truth"]
            writer.writerow(
                [
                    sample["id"],
                    sample["patient_id"],
                    sample["video_id"],
                    sample["split"],
                    gt["label"],
                    len(gt["annotations"]),
                    ";".join(sorted({a["category"] for a in gt["annotations"]})),
                ]
            )
    return catalog


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the CADICA website demo sample catalog.")
    parser.add_argument(
        "--index",
        default=str(PROJECT_ROOT / "data" / "processed" / "CADICA" / "metadata" / "preprocessing_index.json"),
    )
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "website" / "data"))
    parser.add_argument("--lesion-count", type=int, default=12)
    parser.add_argument("--nonlesion-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    catalog = build_catalog(
        Path(args.index),
        output_dir=Path(args.output_dir),
        lesion_count=args.lesion_count,
        nonlesion_count=args.nonlesion_count,
        seed=args.seed,
    )
    print(
        "Wrote catalog with %d samples (%d lesion / %d nonlesion) to %s"
        % (
            len(catalog["samples"]),
            sum(1 for s in catalog["samples"] if s["ground_truth"]["label"] == "lesion"),
            sum(1 for s in catalog["samples"] if s["ground_truth"]["label"] == "nonlesion"),
            Path(args.output_dir).resolve(),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
