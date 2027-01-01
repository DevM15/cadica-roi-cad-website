#!/usr/bin/env python
"""External evaluation of the CADICA-trained ROI localizer on ARCADE stenosis.

Runs the FCOS localizer (trained only on CADICA training patients) on ARCADE
stenosis images (official test/val splits), comparing top-K proposals with the
ARCADE COCO stenosis boxes. No ARCADE labels are used for training or tuning.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import torch
from torchvision.models.detection import fcos_resnet50_fpn
from torchvision.ops import box_iou

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_model(checkpoint: Path, input_size: int | None = None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    size = int(input_size or payload.get("min_size") or payload.get("max_size") or 320)
    model = fcos_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        min_size=size,
        max_size=size,
        score_thresh=0.02,
        nms_thresh=0.3,
        detections_per_img=5,
        trainable_backbone_layers=5,
    )
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def evaluate_split(model, split: str, processed_root: Path, annotation_json: Path, topk: int = 5, batch_size: int = 4, device: str = "cpu"):
    coco = json.loads(annotation_json.read_text(encoding="utf-8"))
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    gt_by_image: dict[int, list[list[float]]] = {}
    for ann in annotations:
        bbox = [float(v) for v in ann.get("bbox", [])]
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            continue
        x, y, w, h = bbox
        gt_by_image.setdefault(int(ann["image_id"]), []).append([x, y, x + w, y + h])

    image_dir = processed_root / "images" / split
    paths = []
    for info in images:
        p = image_dir / info["file_name"]
        if p.is_file():
            paths.append((int(info["id"]), p, info.get("file_name")))
    print("split", split, "images in coco", len(images), "found processed", len(paths),
          "gt images", len(gt_by_image), flush=True)

    # inference in batches of images
    predictions: dict[int, list[list[float]]] = {}
    scores: dict[int, list[float]] = {}
    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        tensors = []
        for _id, p, _name in chunk:
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError("cannot read " + str(p))
            arr = np.stack([gray, gray, gray], axis=0).astype(np.float32) / 255.0
            tensors.append(torch.from_numpy(arr))
        if device != "cpu":
            tensors = [t.to(device) for t in tensors]
        with torch.no_grad():
            outputs = model(tensors)
        for (image_id, _p, _name), out in zip(chunk, outputs):
            boxes = out["boxes"].detach().cpu().numpy()
            scs = out["scores"].detach().cpu().numpy()
            order = np.argsort(scs)[::-1][:topk]
            predictions[image_id] = [boxes[i].tolist() for i in order]
            scores[image_id] = [float(scs[i]) for i in order]
        if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(paths):
            print("  %s %d/%d" % (split, min(start + batch_size, len(paths)), len(paths)), flush=True)

    total_gt = 0
    hit = {k: 0 for k in (1, 3, 5)}
    ious = []
    proposal_counts = []
    iou_hits = {0.1: 0, 0.3: 0, 0.5: 0}
    for image_id, _p, _name in paths:
        props = predictions.get(image_id, [])
        proposal_counts.append(len(props))
        gts = gt_by_image.get(image_id, [])
        if not gts or not props:
            if gts and not props:
                total_gt += len(gts)
                ious.extend([0.0] * len(gts))
            continue
        p_t = torch.tensor(props, dtype=torch.float32)
        for gt in gts:
            total_gt += 1
            g_t = torch.tensor([gt], dtype=torch.float32)
            iou = float(box_iou(g_t, p_t)[0].max().item())
            ious.append(iou)
            for k in (1, 3, 5):
                if any(b[0] <= (gt[0] + gt[2]) / 2 <= b[2] and b[1] <= (gt[1] + gt[3]) / 2 <= b[3] for b in props[:k]):
                    hit[k] += 1
            for thr in iou_hits:
                if iou >= thr:
                    iou_hits[thr] += 1

    return {
        "split": split,
        "n_images": len(paths),
        "n_images_with_gt": len(gt_by_image),
        "n_gt_boxes": total_gt,
        "avg_topk_proposals": float(np.mean(proposal_counts)) if proposal_counts else 0.0,
        "proposal_center_recall": {("top%d" % k): (hit[k] / max(1, total_gt)) for k in (1, 3, 5)},
        "proposal_iou_recall": {("iou>=%.1f" % t): (v / max(1, total_gt)) for t, v in iou_hits.items()},
        "mean_best_iou": float(np.mean(ious)) if ious else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="External evaluation of CADICA localizer on ARCADE stenosis.")
    parser.add_argument("--localizer", default=str(PROJECT_ROOT / "outputs" / "screening" / "checkpoints" / "localizer_fcos_2ep.pt"))
    parser.add_argument("--processed-root", default=str(PROJECT_ROOT / "data" / "processed" / "ARCADE" / "stenosis"))
    parser.add_argument("--raw-root", default=str(PROJECT_ROOT / "Dataset" / "Angiograph" / "arcade" / "stenosis"))
    parser.add_argument("--splits", default="test,val")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "screening" / "reports" / "experiments_t4" / "arcade_localizer_external_results.json"))
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(12, torch.get_num_threads())))
    device = "cpu"
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = "cuda"
    model, payload = load_model(Path(args.localizer))
    model.to(device)
    print("loaded localizer", args.localizer, "model", payload.get("model_name"),
          "input_size", payload.get("min_size"), "train_frames", payload.get("train_frames"),
          "epochs", payload.get("epochs"), "device", device, flush=True)

    results = {"localizer": str(args.localizer),
               "training": {"frames": payload.get("train_frames"), "epochs": payload.get("epochs"),
                            "input_size": payload.get("min_size")},
               "note": "FCOS trained on CADICA training patients only; ARCADE labels unused for training/tuning.",
               "splits": {}}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        ann = Path(args.raw_root) / split / "annotations" / ("%s.json" % split)
        if not ann.is_file():
            print("missing annotations", ann)
            continue
        results["splits"][split] = evaluate_split(model, split, Path(args.processed_root), ann, topk=args.topk, device=device)
        print(split, json.dumps(results["splits"][split], indent=2), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
