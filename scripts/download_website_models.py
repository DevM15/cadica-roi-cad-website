#!/usr/bin/env python
"""Download the website model weights from the public Hugging Face model repo.

The weights are ~340 MB total and live at https://huggingface.co/DevMistry/cadica-roi-cad-models
(GitHub blocks files >100 MB, so the models are hosted on HF and downloaded here).

Usage:
    python scripts/download_website_models.py
    python scripts/download_website_models.py --repo DevMistry/cadica-roi-cad-models --out website/model
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "DevMistry/cadica-roi-cad-models"
FILES = [
    "roi_localizer_fcos.pt",
    "roi_crop_swin.pt",
    "screening_swin_best.pt",
]


def download(repo: str, name: str, target: Path, force: bool = False) -> bool:
    if target.is_file() and not force and target.stat().st_size > 1_000_000:
        print("skip (exists) %s (%.1f MB)" % (target, target.stat().st_size / 1e6))
        return True
    url = "https://huggingface.co/%s/resolve/main/%s" % (repo, name)
    tmp = target.with_name(target.name + ".part")
    print("downloading %s -> %s" % (url, target), flush=True)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "cadica-website-downloader"})
        with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            got = 0
            started = time.time()
            last_print = 0.0
            while True:
                chunk = response.read(4 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                got += len(chunk)
                now = time.time()
                if now - last_print > 5:
                    last_print = now
                    if total:
                        print("  %.1f / %.1f MB (%.0f%%)" % (got / 1e6, total / 1e6, 100.0 * got / total), flush=True)
                    else:
                        print("  %.1f MB" % (got / 1e6), flush=True)
        if tmp.stat().st_size <= 1_000_000:
            raise RuntimeError("downloaded file is unexpectedly small")
        os.replace(tmp, target)
        print("  saved %s (%.1f MB in %.0fs)" % (target.name, target.stat().st_size / 1e6, time.time() - started), flush=True)
        return True
    except Exception as exc:  # noqa: BLE001
        print("  FAILED %s: %s" % (name, exc), flush=True)
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download CADICA website model weights from HF.")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "website" / "model"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name in FILES:
        ok = download(args.repo, name, out / name, force=args.force) and ok
    if not ok:
        print("One or more model files failed to download. Check network access or the HF repo.")
        return 1
    print("All model files ready in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
