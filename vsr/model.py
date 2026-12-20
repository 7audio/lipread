"""ONNX Runtime wrapper for the visual-only Auto-AVSR CTC model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PIXEL_MEAN = 0.421
PIXEL_STD = 0.165
MAX_FRAMES = 500


class LipReadingModel:
    def __init__(self, model_path: Path, tokens_path: Path):
        import onnxruntime as ort

        self.tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or inputs[0].name != "video":
            raise RuntimeError(f"unexpected ONNX inputs: {[i.name for i in inputs]}")
        if not outputs or outputs[0].name != "log_probs":
            raise RuntimeError(f"unexpected ONNX outputs: {[o.name for o in outputs]}")

    def predict_log_probs(self, crops_uint8: np.ndarray) -> np.ndarray:
        if crops_uint8.ndim != 3 or crops_uint8.shape[1:] != (88, 88):
            raise ValueError(f"expected crops [T, 88, 88], got {crops_uint8.shape}")
        if crops_uint8.shape[0] > MAX_FRAMES:
            crops_uint8 = crops_uint8[:MAX_FRAMES]
        video = (crops_uint8.astype(np.float32) / 255.0 - PIXEL_MEAN) / PIXEL_STD
        video = video[None, None, ...]
        log_probs = self.session.run(["log_probs"], {"video": video})[0]
        return np.asarray(log_probs)
