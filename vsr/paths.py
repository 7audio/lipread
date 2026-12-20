from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
WEB_DIR = ROOT / "web"
SAMPLES_DIR = ROOT / "samples"

MODEL_PATH = MODELS_DIR / "lipread_ctc.int8.onnx"
TOKENS_PATH = MODELS_DIR / "tokens.json"
SHORT_RANGE_DETECTOR = MODELS_DIR / "blaze_face_short_range.tflite"
FULL_RANGE_DETECTOR = MODELS_DIR / "blaze_face_full_range.tflite"
MEAN_FACE_PATH = ASSETS_DIR / "20words_mean_face.npy"
SAMPLE_CLIP = SAMPLES_DIR / "lrs3_greenhouse.mp4"
SAMPLE_TRANSCRIPT = (
    "what is the exact relationship between levels of greenhouse gases and planetary"
)


def missing_assets() -> list[str]:
    required = [
        MODEL_PATH,
        TOKENS_PATH,
        SHORT_RANGE_DETECTOR,
        FULL_RANGE_DETECTOR,
        MEAN_FACE_PATH,
    ]
    return [str(path) for path in required if not path.exists()]
