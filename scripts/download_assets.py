#!/usr/bin/env python3
"""Download the pretrained lip-reading model and face-detector weights."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

ASSETS = [
    {
        "url": "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/lipread_ctc.int8.onnx",
        "path": MODELS / "lipread_ctc.int8.onnx",
        "sha256": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
    },
    {
        "url": "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json",
        "path": MODELS / "tokens.json",
        "sha256": "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
    },
    {
        "url": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "path": MODELS / "blaze_face_short_range.tflite",
        "sha256": None,
    },
    {
        "url": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
        "path": MODELS / "blaze_face_full_range.tflite",
        "sha256": None,
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} ...")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    for asset in ASSETS:
        path: Path = asset["path"]
        expected = asset["sha256"]
        if path.exists() and (expected is None or sha256_file(path) == expected):
            print(f"OK  {path.name}")
            continue
        download(asset["url"], path)
        if expected and sha256_file(path) != expected:
            print(f"Checksum mismatch for {path.name}", file=sys.stderr)
            return 1
        print(f"OK  {path.name}")
    print("All assets are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
