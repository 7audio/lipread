"""MediaPipe BlazeFace detector returning Auto-AVSR's four stable points."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Keypoint order used by Auto-AVSR / BlazeFace:
# 0 right eye, 1 left eye, 2 nose tip, 3 mouth centre.
STABLE_POINTS = 4


class FaceDetector:
    def __init__(self, short_range_model: Path, full_range_model: Path | None = None):
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._short = self._make_detector(vision, short_range_model)
        self._full = (
            self._make_detector(vision, full_range_model) if full_range_model else None
        )

    def _make_detector(self, vision, model_path: Path):
        options = vision.FaceDetectorOptions(
            base_options=self._mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=0.5,
        )
        return vision.FaceDetector.create_from_options(options)

    def close(self) -> None:
        self._short.close()
        if self._full is not None:
            self._full.close()

    def detect_bgr(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Return a (4, 2) array of pixel landmarks, or None if no face."""
        rgb = frame_bgr[:, :, ::-1].copy()
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        landmarks = self._detect_with(self._short, image, frame_bgr.shape)
        if landmarks is None and self._full is not None:
            landmarks = self._detect_with(self._full, image, frame_bgr.shape)
        return landmarks

    def detect_video(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        return [self.detect_bgr(frame) for frame in frames_bgr]

    def _detect_with(self, detector, image, shape) -> np.ndarray | None:
        result = detector.detect(image)
        if not result.detections:
            return None

        height, width = shape[:2]
        best = None
        best_size = -1
        for detection in result.detections:
            box = detection.bounding_box
            size = int(box.width) + int(box.height)
            if size > best_size:
                best = detection
                best_size = size
        if best is None or len(best.keypoints) < STABLE_POINTS:
            return None

        points = []
        for keypoint in best.keypoints[:STABLE_POINTS]:
            points.append([keypoint.x * width, keypoint.y * height])
        return np.asarray(points, dtype=np.float64)
