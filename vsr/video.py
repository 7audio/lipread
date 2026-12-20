"""Decode video files or JPEG frames without using the audio track."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vsr.crop import TARGET_FPS, resample_frames


def read_video_frames(path: str | Path) -> tuple[list[np.ndarray], float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"Video contained no frames: {path}")
    if fps <= 1e-3:
        fps = TARGET_FPS
    return resample_frames(frames, fps, TARGET_FPS), TARGET_FPS


def decode_image_bytes(payload: bytes) -> np.ndarray:
    array = np.frombuffer(payload, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("Could not decode an image frame.")
    return frame
