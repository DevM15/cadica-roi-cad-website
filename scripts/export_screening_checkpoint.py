#!/usr/bin/env python
"""Export a training checkpoint to a single-file inference bundle for the website.

Keeps only what ScreeningInference needs (model weights + model config + transform
/ FSE preprocessing + class names + decision threshold) and drops optimizer,
scheduler, scaler and training history.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPORT_FORMAT = "screening_inference_v1"
TRAINING_CONFIG_KEYS = ("positive_class", "decision_threshold", "mixed_precision")


def export_payload(
    checkpoint: dict[str, Any],
    source_checkpoint: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the inference-only checkpoint payload from a full training checkpoint."""
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Invalid training checkpoint: missing model_state_dict")
    model_config = dict(checkpoint.get("model_config", {}) or {})
    # Weights are supplied by model_state_dict; never re-download pretrained weights at load time.
    model_config["pretrained"] = False
    training_config = dict(checkpoint.get("training_config", {}) or {})
    training_subset = {
        key: training_config[key] for key in TRAINING_CONFIG_KEYS if key in training_config
    }
    if "decision_threshold" in checkpoint and "decision_threshold" not in training_subset:
        training_subset["decision_threshold"] = checkpoint["decision_threshold"]
    preprocessing = dict(checkpoint.get("preprocessing", {}) or {})
    payload: dict[str, Any] = {
        "checkpoint_version": 1,
        "export_format": EXPORT_FORMAT,
        "model_state_dict": checkpoint["model_state_dict"],
        "model_config": model_config,
        "class_names": list(checkpoint.get("class_names", [])),
        "preprocessing": preprocessing,
        "training_config": training_subset,
        "decision_threshold": float(
            training_subset.get(
                "decision_threshold", checkpoint.get("decision_threshold", 0.5)
            )
        ),
        "export_metadata": {
            "source_checkpoint": str(source_checkpoint) if source_checkpoint else None,
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": (
                "Inference-only export of a screening training checkpoint. Research demo; "
                "not a clinical diagnostic model."
            ),
            "source_best_metric": checkpoint.get("best_metric"),
            "source_best_value": checkpoint.get("best_value"),
            "source_best_epoch": checkpoint.get("best_epoch"),
            "evaluation_metrics": metrics,
        },
    }
    return payload


def verify_inference(
    output_path: Path,
    default_apply_fse: bool = True,
) -> dict[str, Any]:
    """Instantiate ScreeningInference from the exported file and run a dummy predict."""
    from src.inference.screening_inference import ScreeningInference

    inference = ScreeningInference(output_path, device="cpu", default_apply_fse=default_apply_fse)
    dummy = np.zeros((256, 256), dtype=np.uint8)
    result = inference.predict(dummy, apply_fse=default_apply_fse)
    return {
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "class_names": list(inference.class_names),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export screening checkpoint for website inference.")
    parser.add_argument("--checkpoint", required=True, help="Path to a training checkpoint (.pt)")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "website" / "model" / "screening_swin_best.pt"),
    )
    parser.add_argument(
        "--metrics-json",
        default=None,
        help="Optional evaluation_*.json to attach (test metrics) as metadata",
    )
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metrics = None
    if args.metrics_json:
        metrics_path = Path(args.metrics_json)
        if not metrics_path.is_file():
            raise SystemExit(f"Metrics JSON not found: {metrics_path}")
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        raw_metrics = raw.get("metrics", raw) if isinstance(raw, dict) else {}
        metrics = {
            "split": raw.get("split") if isinstance(raw, dict) else None,
            "num_samples": raw.get("num_samples") if isinstance(raw, dict) else None,
            "accuracy": raw_metrics.get("accuracy"),
            "f1": raw_metrics.get("f1", raw_metrics.get("f1_macro")),
            "roc_auc": raw_metrics.get("roc_auc"),
            "source": str(metrics_path),
        }

    exported = export_payload(payload, source_checkpoint=str(checkpoint_path), metrics=metrics)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    torch.save(exported, temporary)
    temporary.replace(output_path)
    print(f"Wrote {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")
    print(
        "Dropped training state; kept keys:",
        ", ".join(sorted(exported.keys())),
    )
    if not args.skip_verify:
        result = verify_inference(output_path)
        print("Verified with ScreeningInference:", json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
