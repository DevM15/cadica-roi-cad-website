#!/usr/bin/env python
"""Build the OOD reference bank for the website screening model.

Extracts Swin-Tiny backbone features for a sample of CADICA training frames,
stores a normalised feature bank, and calibrates the OOD distance threshold on
held-out validation frames (99th percentile of cosine distance to the bank).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.screening_inference import ScreeningInference
from src.training.screening.setup import build_screening_bundle_from_configs
from src.utils.config import load_config, load_dataset_config


def extract_features(inference: ScreeningInference, paths: list[Path], batch_size: int = 32):
    feats_all = []
    logits_all = []
    device = inference.device
    start = time.time()
    for start_idx in range(0, len(paths), batch_size):
        chunk = paths[start_idx:start_idx + batch_size]
        tensors = [inference._prepare_tensor(path, apply_fse=False) for path in chunk]
        batch = torch.stack(tensors, dim=0).to(device)
        with torch.inference_mode():
            features = inference.model.backbone(batch)
            if features.ndim > 2:
                features = torch.flatten(features, 1)
            logits = inference.model.head(features)
        feats_all.append(features.detach().float().cpu().numpy())
        logits_all.append(logits.detach().float().cpu().numpy())
        done = min(start_idx + batch_size, len(paths))
        if (done // batch_size) % 5 == 0 or done == len(paths):
            print("  extracted %d/%d in %.1fs" % (done, len(paths), time.time() - start), flush=True)
    return np.concatenate(feats_all, axis=0), np.concatenate(logits_all, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build OOD reference bank for website model.")
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "website" / "model" / "screening_swin_best.pt"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "website" / "data" / "ood_reference.npz"))
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-val", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence-threshold", type=float, default=0.60)
    parser.add_argument("--entropy-threshold", type=float, default=0.66)
    parser.add_argument("--quantile", type=float, default=0.99)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    dataset_config = load_dataset_config()
    model_config = load_config("model")
    training_config = load_config("training")
    pipeline_config = load_config("pipeline")
    bundle = build_screening_bundle_from_configs(
        dataset_config, model_config, training_config,
        pipeline_config=pipeline_config, source_name="CADICA",
    )
    rng = np.random.RandomState(args.seed)
    train_samples = list(bundle.subset("train"))
    val_samples = list(bundle.subset("val"))
    idx_tr = rng.choice(len(train_samples), min(args.n_train, len(train_samples)), replace=False)
    idx_va = rng.choice(len(val_samples), min(args.n_val, len(val_samples)), replace=False)
    train_paths = [Path(train_samples[i].image_path) for i in idx_tr]
    val_paths = [Path(val_samples[i].image_path) for i in idx_va]
    print("building OOD reference for", checkpoint.name,
          "train_ref=%d val_ref=%d" % (len(train_paths), len(val_paths)), flush=True)

    inference = ScreeningInference(checkpoint, device=args.device, default_apply_fse=False)
    torch.set_num_threads(max(1, min(12, torch.get_num_threads())))
    print("extracting train features...", flush=True)
    train_feats, _ = extract_features(inference, train_paths, args.batch_size)
    print("extracting validation features...", flush=True)
    val_feats, val_logits = extract_features(inference, val_paths, args.batch_size)

    bank = train_feats.astype(np.float32)
    bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-8)
    val_norm = val_feats.astype(np.float32)
    val_norm = val_norm / np.maximum(np.linalg.norm(val_norm, axis=1, keepdims=True), 1e-8)
    sims = val_norm @ bank.T
    distances = 1.0 - np.max(sims, axis=1)
    threshold = float(np.quantile(distances, args.quantile))
    probs = np.exp(val_logits - val_logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    conf = probs.max(axis=1)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)

    np.savez_compressed(
        out,
        feature_bank=bank,
        distance_threshold=np.float32(threshold),
        confidence_threshold=np.float32(args.confidence_threshold),
        entropy_threshold=np.float32(args.entropy_threshold),
        metadata=np.array(
            "checkpoint=%s;n_train=%d;n_val=%d;quantile=%.3f;seed=%d;created=%s"
            % (checkpoint.name, len(train_paths), len(val_paths), args.quantile, args.seed,
               time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        ),
    )
    print("OOD distance quantiles (val): q50=%.4f q90=%.4f q95=%.4f q99=%.4f -> threshold=%.4f"
          % tuple(list(np.quantile(distances, [0.50, 0.90, 0.95, 0.99])) + [threshold]))
    print("val confidence: median=%.3f q25=%.3f; entropy median=%.3f max=%.3f"
          % (float(np.median(conf)), float(np.quantile(conf, 0.25)),
             float(np.median(entropy)), float(entropy.max())))
    print("wrote", out, "(%.2f MB)" % (out.stat().st_size / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
