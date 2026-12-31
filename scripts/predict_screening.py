#!/usr/bin/env python
"""Run screening inference on one or more angiography keyframes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.screening_inference import ScreeningInference
from src.utils.config import resolve_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict screening classes for keyframes.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("inputs", nargs="+", help="Image paths")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Treat inputs as raw angiography images and apply FSE before inference. "
        "Omit for Step 2 FSE-processed inputs.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    inference = ScreeningInference(
        checkpoint_path=resolve_path(args.checkpoint),
        device=args.device,
        default_apply_fse=args.raw,
    )
    input_paths = [resolve_path(item) for item in args.inputs]
    results = inference.predict_batch(input_paths, batch_size=args.batch_size)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if args.output:
        output_path = resolve_path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Saved predictions: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
