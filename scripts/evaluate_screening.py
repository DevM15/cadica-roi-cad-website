#!/usr/bin/env python
"""Evaluate a trained Swin screening checkpoint on a held-out split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.screening_dataset import ScreeningDataset
from src.models.screening import ScreeningModelConfig, SwinScreeningModel
from src.training.screening import (
    ScreeningTrainer,
    build_prediction_records,
    evaluate_model,
    make_dataloader,
    render_metrics_markdown,
)
from src.training.screening.analysis import (
    create_calibration_plot,
    create_class_distribution_plot,
    create_confusion_matrix_plot,
    create_loss_curves,
    create_pr_plot,
    create_roc_plot,
)
from src.training.screening.metrics import calibration_analysis
from src.training.screening.setup import (
    build_screening_bundle_from_configs,
    transform_config_from_checkpoint,
)
from src.utils.config import load_config, load_dataset_config, resolve_path
from src.utils.device import resolve_device


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate screening checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config-dir", default=None)
    parser.add_argument("--source", default="CADICA")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    checkpoint_path = resolve_path(args.checkpoint)
    checkpoint = ScreeningTrainer.load_checkpoint_file(checkpoint_path, map_location="cpu")
    class_names = [str(name) for name in checkpoint["class_names"]]
    model_config = ScreeningModelConfig.from_mapping(checkpoint.get("model_config", {}))
    transform_config = transform_config_from_checkpoint(checkpoint)
    device = resolve_device(args.device)

    dataset_config = load_dataset_config(args.config_dir)
    model_yaml = load_config("model", base_dir=args.config_dir)
    training_yaml = load_config("training", base_dir=args.config_dir)
    pipeline_yaml = load_config("pipeline", base_dir=args.config_dir)
    # Use checkpoint model classes to keep the dataset mapping consistent with training.
    model_yaml = json.loads(json.dumps(model_yaml))
    model_yaml.setdefault("stages", {}).setdefault("screening", {})["classes"] = class_names
    bundle = build_screening_bundle_from_configs(
        dataset_config,
        model_yaml,
        training_yaml,
        pipeline_config=pipeline_yaml,
        source_name=args.source,
    )
    samples = bundle.subset(args.split)
    if args.max_samples:
        samples = samples[: int(args.max_samples)]
    if not samples:
        raise SystemExit(f"No samples available for split '{args.split}'.")

    dataset = ScreeningDataset(samples, transform_config=transform_config)
    pin_memory = bool(device.type == "cuda" and torch.cuda.is_available())
    loader = make_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        seed=0,
        pin_memory=pin_memory,
    )
    model = SwinScreeningModel(model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    criterion = nn.CrossEntropyLoss()

    threshold = float(args.threshold)
    checkpoint_threshold = checkpoint.get("training_config", {}).get("decision_threshold")
    if checkpoint_threshold is not None:
        checkpoint_threshold = float(checkpoint_threshold)
        if threshold == 0.5 and checkpoint_threshold != threshold:
            threshold = checkpoint_threshold
    result = evaluate_model(
        model,
        loader,
        device,
        class_names,
        criterion=criterion,
        mixed_precision=bool(
            checkpoint.get("training_config", {}).get("mixed_precision", True)
        ),
        positive_class=checkpoint.get("training_config", {}).get("positive_class"),
        threshold=threshold,
    )
    metrics = result["metrics"]
    predictions = build_prediction_records(
        samples,
        result["indices"],
        result["true_labels"],
        result["predicted_labels"],
        result["probabilities"],
        class_names,
    )

    output_dir = (
        resolve_path(args.output_dir)
        if args.output_dir
        else resolve_path(
            checkpoint.get("training_config", {}).get(
                "report_dir", "outputs/screening/reports"
            )
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = resolve_path(
        checkpoint.get("training_config", {}).get(
            "prediction_dir", "outputs/screening/predictions"
        )
    )
    prediction_dir.mkdir(parents=True, exist_ok=True)

    positive_class = checkpoint.get("training_config", {}).get("positive_class")
    positive_index = class_names.index(positive_class) if positive_class in class_names else 1
    calibration = calibration_analysis(
        result["true_labels"],
        result["probabilities"],
        class_names,
        positive_class=positive_class,
    )
    plot_paths: dict[str, str] = {}
    if not args.no_plots:
        figures_dir = output_dir / "figures"
        figures_dir.mkdir(parents=True, exist_ok=True)
        created = create_confusion_matrix_plot(
            metrics["confusion_matrix"],
            class_names,
            figures_dir / f"confusion_matrix_{args.split}.png",
        )
        plot_paths["confusion_matrix"] = str(created)
        roc_path = create_roc_plot(
            result["true_labels"],
            result["probabilities"],
            positive_index,
            class_names,
            figures_dir / f"roc_curve_{args.split}.png",
            roc_auc=metrics.get("roc_auc"),
        )
        if roc_path:
            plot_paths["roc_curve"] = str(roc_path)
        pr_path = create_pr_plot(
            result["true_labels"],
            result["probabilities"],
            positive_index,
            class_names,
            figures_dir / f"pr_curve_{args.split}.png",
            pr_auc=metrics.get("pr_auc"),
        )
        if pr_path:
            plot_paths["pr_curve"] = str(pr_path)
        class_dist_path = create_class_distribution_plot(
            metrics["true_distribution"],
            metrics["predicted_distribution"],
            figures_dir / f"class_distribution_{args.split}.png",
        )
        plot_paths["class_distribution"] = str(class_dist_path)
        calibration_path, calibration = create_calibration_plot(
            result["true_labels"],
            result["probabilities"],
            class_names,
            positive_class,
            figures_dir / f"calibration_{args.split}.png",
        )
        if calibration_path:
            plot_paths["calibration"] = str(calibration_path)
        history = checkpoint.get("history", [])
        if history:
            loss_path = create_loss_curves(
                history, figures_dir / "training_loss_curves.png"
            )
            if loss_path:
                plot_paths["loss_curves"] = str(loss_path)

    report = {
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "num_samples": len(samples),
        "class_names": class_names,
        "loss": result["loss"],
        "threshold": threshold,
        "metrics": metrics,
        "calibration": calibration,
        "plots": plot_paths,
        "predictions_file": None,  # filled below
        "class_distribution": {
            split: bundle.class_distribution[split] for split in ("train", "val", "test")
        },
        "note": "Image-level classification metrics only; not clinical diagnostic performance.",
    }
    json_path = output_dir / f"evaluation_{args.split}.json"
    md_path = output_dir / f"evaluation_{args.split}.md"
    predictions_path = prediction_dir / f"predictions_{args.split}.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    md_path.write_text(
        render_metrics_markdown(metrics, title=f"Screening Evaluation ({args.split})"),
        encoding="utf-8",
    )
    predictions_path.write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    report["predictions_file"] = str(predictions_path)
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )

    print(f"Split: {args.split} | samples={len(samples)}")
    print(
        f"accuracy={metrics['accuracy']:.4f} balanced_accuracy={metrics['balanced_accuracy']:.4f} "
        f"precision={metrics.get('precision', metrics['precision_macro']):.4f} "
        f"recall={metrics.get('recall', metrics['recall_macro']):.4f} "
        f"f1={metrics.get('f1', metrics['f1_macro']):.4f} "
        f"roc_auc={metrics['roc_auc']}"
    )
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")
    print(f"Predictions: {predictions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
