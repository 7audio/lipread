"""End-to-end visual speech recognition from frames or a video file."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vsr.crop import MODEL_SIZE, MouthCropper, TARGET_FPS
from vsr.decode import greedy_ctc_decode
from vsr.detector import FaceDetector
from vsr.model import MAX_FRAMES, LipReadingModel
from vsr.paths import (
    FULL_RANGE_DETECTOR,
    MEAN_FACE_PATH,
    MODEL_PATH,
    SHORT_RANGE_DETECTOR,
    TOKENS_PATH,
    missing_assets,
)
from vsr.video import read_video_frames


@dataclass
class RecognitionResult:
    text: str
    frames: int
    fps: float
    faces_detected: int
    face_detect_ratio: float
    duration_s: float
    mouth_preview_png: bytes | None = None

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload.pop("mouth_preview_png", None)
        return payload


class LipReader:
    """Reusable lip-reading engine. Camera capture stays outside this class."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        tokens_path: Path = TOKENS_PATH,
        detector_short: Path = SHORT_RANGE_DETECTOR,
        detector_full: Path = FULL_RANGE_DETECTOR,
        mean_face_path: Path = MEAN_FACE_PATH,
    ):
        missing = missing_assets()
        if missing:
            raise FileNotFoundError(
                "Missing model assets. Run `python scripts/download_assets.py`. "
                + ", ".join(missing)
            )
        self.detector = FaceDetector(detector_short, detector_full)
        self.cropper = MouthCropper(mean_face_path)
        self.model = LipReadingModel(model_path, tokens_path)

    def close(self) -> None:
        self.detector.close()

    def detect_face(self, frame_bgr: np.ndarray) -> dict:
        landmarks = self.detector.detect_bgr(frame_bgr)
        if landmarks is None:
            return {"face": False, "mouth": False, "landmarks": None}
        mouth = landmarks[3]
        height, width = frame_bgr.shape[:2]
        mouth_ok = 0.0 <= mouth[0] < width and 0.0 <= mouth[1] < height
        return {
            "face": True,
            "mouth": bool(mouth_ok),
            "landmarks": landmarks.tolist(),
        }

    def recognize_video(self, path: str | Path) -> RecognitionResult:
        frames, fps = read_video_frames(path)
        return self.recognize_frames(frames, fps=fps)

    def recognize_frames(
        self, frames_bgr: list[np.ndarray], fps: float = TARGET_FPS
    ) -> RecognitionResult:
        if len(frames_bgr) < 8:
            raise RuntimeError("Need at least 8 video frames (about 0.3 s) to read lips.")
        if len(frames_bgr) > MAX_FRAMES:
            frames_bgr = frames_bgr[:MAX_FRAMES]

        landmarks = self.detector.detect_video(frames_bgr)
        crops, info = self.cropper.crop_sequence(frames_bgr, landmarks)
        if crops.shape[1:] != (MODEL_SIZE, MODEL_SIZE):
            raise RuntimeError(f"unexpected crop shape {crops.shape}")

        log_probs = self.model.predict_log_probs(crops)
        text = greedy_ctc_decode(log_probs, self.model.tokens)
        preview = _mouth_strip(crops)
        return RecognitionResult(
            text=text,
            frames=int(crops.shape[0]),
            fps=float(fps),
            faces_detected=int(info["faces_detected"]),
            face_detect_ratio=float(info["face_detect_ratio"]),
            duration_s=float(crops.shape[0] / fps),
            mouth_preview_png=preview,
        )


def _mouth_strip(crops: np.ndarray, count: int = 8) -> bytes:
    import cv2

    if len(crops) == 0:
        return b""
    indexes = np.linspace(0, len(crops) - 1, num=min(count, len(crops)), dtype=int)
    tiles = [cv2.resize(crops[i], (88, 88), interpolation=cv2.INTER_NEAREST) for i in indexes]
    strip = np.concatenate(tiles, axis=1)
    ok, encoded = cv2.imencode(".png", strip)
    if not ok:
        return b""
    return encoded.tobytes()
