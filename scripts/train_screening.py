#!/usr/bin/env python
"""Train the Swin Transformer keyframe screening model (manual invocation only)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.screening_dataset import inspect_screening_label_sources
from src.models.screening import SwinScreeningModel
from src.training.screening import (
    ScreeningTrainer,
    ScreeningTrainingConfig,
    make_dataloader,
    seed_everything,
)
from src.data.screening_audit import audit_screening_dataset
from src.training.screening.setup import (
    build_datasets_from_bundle,
    build_preprocessing_metadata,
    build_screening_bundle_from_configs,
    protected_screening_directories,
    screening_model_config_from_configs,
    validate_loader_counts,
)
from src.utils.config import load_config, load_dataset_config, resolve_path
from src.utils.device import dataloader_pin_memory, get_device_info, resolve_device


def _stratified_debug_slice(samples: list, limit: int, class_names: list[str]) -> list:
    """Deterministic debug subset that keeps every available class represented."""
    if limit <= 0 or limit >= len(samples):
        return list(samples)
    buckets = {name: [s for s in samples if s.label_name == name] for name in class_names}
    selected = []
    while len(selected) < limit and any(buckets.values()):
        for name in class_names:
            if buckets[name] and len(selected) < limit:
                selected.append(buckets[name].pop(0))
    return sorted(selected, key=lambda sample: sample.sample_id)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Swin Transformer keyframe screening model.")
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--source", default="CADICA", help="Configured screening label source")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume-from", default=None, help="Checkpoint path (or 'auto' for last.pt)")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Debug/smoke subset")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Debug/smoke subset")
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.config_dir)
    model_config = load_config("model", base_dir=args.config_dir)
    training_config = load_config("training", base_dir=args.config_dir)
    pipeline_config = load_config("pipeline", base_dir=args.config_dir)

    print("Screening label sources:", json.dumps(inspect_screening_label_sources(dataset_config), indent=2))
    overrides = {
        "device": args.device,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "resume_from": args.resume_from,
    }
    config = ScreeningTrainingConfig.from_configs(
        training_config, model_config=model_config, overrides=overrides
    )
    # Full-training artifacts (Step 3.1) live under protected subdirectories so
    # the archived Step 3 smoke checkpoints/reports are preserved untouched.
    is_smoke = bool(args.max_train_samples or args.max_val_samples)
    protected_dirs = None
    if not is_smoke:
        protected_dirs = protected_screening_directories(config)
        config.checkpoint_dir = protected_dirs["checkpoint_dir"]
        config.report_dir = protected_dirs["report_dir"]
        config.prediction_dir = protected_dirs["prediction_dir"]
        config.log_dir = protected_dirs["log_dir"]
        config.protected_output_dir = True
    if args.resume_from == "auto":
        config.resume_from = config.checkpoint_dir / "last.pt"

    seed_everything(config.seed)
    bundle = build_screening_bundle_from_configs(
        dataset_config,
        model_config,
        training_config,
        pipeline_config=pipeline_config,
        source_name=args.source,
    )
    audit = audit_screening_dataset(bundle.config, dataset_config)
    audit_path = config.report_dir / "screening_dataset_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    print(
        "Dataset audit: "
        f"original={audit['original_dataset']['keyframes_total']} "
        f"processed={audit['processed_dataset']['records']} "
        f"loaded={audit['loaded_dataset']['valid_samples']} "
        f"ready_for_full_training={audit['ready_for_full_training']}"
    )
    print("Dataset summary:", json.dumps(bundle.to_report(), indent=2)[:4000])
    if not bundle.subset("train"):
        raise SystemExit("No training samples available after label mapping and validation split.")
    if not bundle.subset("val"):
        raise SystemExit(
            "No validation samples available. Process more data or adjust screening validation_fraction."
        )

    model_config_obj = screening_model_config_from_configs(model_config)
    if model_config_obj.classes != bundle.config.class_names:
        raise SystemExit(
            f"Model classes {model_config_obj.classes} do not match dataset classes "
            f"{bundle.config.class_names}"
        )
    datasets = build_datasets_from_bundle(
        bundle,
        seed=config.seed,
        augmentation_config=(pipeline_config.get("preprocessing", {}) or {}).get("augmentation"),
    )
    full_train_samples = len(datasets["train"].samples)
    full_val_samples = len(datasets["val"].samples)
    train_samples = list(datasets["train"].samples)
    val_samples = list(datasets["val"].samples)
    if args.max_train_samples:
        train_samples = _stratified_debug_slice(
            train_samples, int(args.max_train_samples), bundle.config.class_names
        )
    if args.max_val_samples:
        val_samples = val_samples[: int(args.max_val_samples)]
    datasets["train"].samples = train_samples
    datasets["val"].samples = val_samples
    if not train_samples or not val_samples:
        raise SystemExit("Train or validation subset is empty after sample limits.")
    run_metadata = {
        "full_train_samples": full_train_samples,
        "full_val_samples": full_val_samples,
        "train_samples_used": len(train_samples),
        "val_samples_used": len(val_samples),
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "smoke_subset": bool(args.max_train_samples or args.max_val_samples),
        "class_distribution_used": {
            "train": dict(
                __import__("collections").Counter(
                    sample.label_name for sample in train_samples
                )
            ),
            "val": dict(
                __import__("collections").Counter(
                    sample.label_name for sample in val_samples
                )
            ),
        },
    }
    split_summary_with_run = {**bundle.split_summary, "training_run": run_metadata}

    expected_train = len(bundle.subset("train"))
    expected_val = len(bundle.subset("val"))
    if not run_metadata["smoke_subset"]:
        if len(train_samples) != expected_train or len(val_samples) != expected_val:
            raise SystemExit(
                "Full-dataset training count mismatch: unexpected sampling after limit-free mode."
            )
        manifest_path = bundle.config.split_manifest
        if manifest_path and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_total = int(manifest.get("num_samples", 0) or 0)
            bundle_total = len(bundle.samples)
            if manifest_total and bundle_total != manifest_total:
                raise SystemExit(
                    "Processed screening samples do not cover the full Step 1 manifest. "
                    f"Loaded {bundle_total} of {manifest_total} manifest samples. "
                    "Run full Step 2 CADICA preprocessing (--limit 0) before final training."
                )

    device = resolve_device(config.device)
    pin_memory = dataloader_pin_memory(device, config.pin_memory)
    train_loader = make_dataloader(
        datasets["train"],
        config.batch_size,
        config.num_workers,
        shuffle=True,
        seed=config.seed,
        pin_memory=pin_memory,
    )
    val_loader = make_dataloader(
        datasets["val"],
        config.batch_size,
        config.num_workers,
        shuffle=False,
        seed=config.seed,
        pin_memory=pin_memory,
    )
    if len(train_loader.dataset) != len(train_samples) or len(val_loader.dataset) != len(val_samples):
        raise SystemExit("DataLoader count mismatch after construction.")
    try:
        validate_loader_counts(
            {"train": len(train_samples), "val": len(val_samples)},
            {"train": train_loader, "val": val_loader},
            allow_smoke=is_smoke,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    print("Device:", device, json.dumps(get_device_info(), indent=2))
    print(
        f"Training samples={len(train_samples)} validation samples={len(val_samples)} "
        f"batch_size={config.batch_size} workers={config.num_workers} epochs={config.epochs}"
    )
    model = SwinScreeningModel(model_config_obj)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model: {model_config_obj.model_name} | parameters={parameter_count:,}")

    preprocessing_metadata = build_preprocessing_metadata(bundle, pipeline_config)
    trainer = ScreeningTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        class_names=bundle.config.class_names,
        model_config=model_config_obj.to_dict(),
        preprocessing_config=preprocessing_metadata,
        split_summary=split_summary_with_run,
        device=device,
    )

    split_report_path = config.report_dir / "dataset_split_summary.json"
    split_report_path.parent.mkdir(parents=True, exist_ok=True)
    split_report_path.write_text(
        json.dumps(
            {**bundle.to_report(), "training_run": run_metadata},
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    try:
        summary = trainer.fit()
    except Exception as exc:
        print(f"Training failed: {type(exc).__name__}: {exc}")
        raise
    print(
        f"Training complete: epochs={summary['epochs_completed']} "
        f"best_{summary['best_metric']}={summary['best_value']} "
        f"best_checkpoint={summary['best_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
