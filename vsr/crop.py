"""Align faces and crop 88x88 mouth patches the way Auto-AVSR was trained."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TARGET_FPS = 25
PATCH_SIZE = 96
MODEL_SIZE = 88
WINDOW_MARGIN = 12


class MouthCropper:
    def __init__(self, mean_face_path: Path):
        self.reference = np.load(mean_face_path)
        if self.reference.shape != (68, 2):
            raise ValueError(f"unexpected mean-face shape {self.reference.shape}")

    def crop_sequence(
        self, frames_bgr: list[np.ndarray], landmarks: list[np.ndarray | None]
    ) -> tuple[np.ndarray, dict]:
        filled = interpolate_landmarks(landmarks)
        if filled is None:
            raise RuntimeError("No face was detected in any frame.")

        patches = []
        for index, frame in enumerate(frames_bgr):
            window = min(WINDOW_MARGIN // 2, index, len(filled) - 1 - index)
            smoothed = np.mean(
                [filled[i] for i in range(index - window, index + window + 1)],
                axis=0,
            )
            smoothed = smoothed + filled[index].mean(axis=0) - smoothed.mean(axis=0)
            aligned, aligned_landmarks = self._align(frame, smoothed)
            patch = _cut_mouth(aligned, aligned_landmarks[3:4])
            if patch.shape != (PATCH_SIZE, PATCH_SIZE):
                patch = cv2.resize(patch, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
            patches.append(patch)

        sequence = np.stack(patches, axis=0)
        margin = (PATCH_SIZE - MODEL_SIZE) // 2
        crops = sequence[:, margin : margin + MODEL_SIZE, margin : margin + MODEL_SIZE]
        detected = sum(lm is not None for lm in landmarks)
        info = {
            "frames": len(frames_bgr),
            "faces_detected": detected,
            "face_detect_ratio": detected / max(len(frames_bgr), 1),
        }
        return crops, info

    def _align(self, frame_bgr: np.ndarray, landmarks: np.ndarray):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        reference = _stable_reference(self.reference)
        transform = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32),
            reference.astype(np.float32),
            method=cv2.LMEDS,
        )[0]
        if transform is None:
            raise RuntimeError("Could not estimate a face alignment transform.")
        warped = cv2.warpAffine(
            gray,
            transform,
            dsize=(256, 256),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_landmarks = landmarks @ transform[:, :2].T + transform[:, 2]
        return warped, warped_landmarks


def interpolate_landmarks(
    landmarks: list[np.ndarray | None],
) -> list[np.ndarray] | None:
    valid = [i for i, item in enumerate(landmarks) if item is not None]
    if not valid:
        return None

    filled: list[np.ndarray | None] = list(landmarks)
    for start, stop in zip(valid, valid[1:]):
        if stop - start <= 1:
            continue
        start_lm = filled[start]
        stop_lm = filled[stop]
        assert start_lm is not None and stop_lm is not None
        delta = stop_lm - start_lm
        for index in range(1, stop - start):
            filled[start + index] = start_lm + (index / float(stop - start)) * delta

    first, last = valid[0], valid[-1]
    for index in range(first):
        filled[index] = filled[first]
    for index in range(last + 1, len(filled)):
        filled[index] = filled[last]
    if any(item is None for item in filled):
        raise RuntimeError("Landmark interpolation left empty frames.")
    return [item for item in filled if item is not None]


def _stable_reference(reference: np.ndarray) -> np.ndarray:
    return np.vstack(
        [
            np.mean(reference[36:42], axis=0),
            np.mean(reference[42:48], axis=0),
            np.mean(reference[31:36], axis=0),
            np.mean(reference[48:68], axis=0),
        ]
    )


def _cut_mouth(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    center_x, center_y = np.mean(landmarks, axis=0)
    half = PATCH_SIZE // 2
    y_min = int(round(np.clip(center_y - half, 0, image.shape[0])))
    y_max = int(round(np.clip(center_y + half, 0, image.shape[0])))
    x_min = int(round(np.clip(center_x - half, 0, image.shape[1])))
    x_max = int(round(np.clip(center_x + half, 0, image.shape[1])))
    patch = np.copy(image[y_min:y_max, x_min:x_max])
    if patch.size == 0:
        raise RuntimeError("Mouth crop was empty.")
    return patch


def resample_frames(frames: list[np.ndarray], src_fps: float, dst_fps: float = TARGET_FPS) -> list[np.ndarray]:
    if not frames:
        return []
    if src_fps <= 1e-3:
        src_fps = dst_fps
    if abs(src_fps - dst_fps) < 0.15:
        return frames
    duration = len(frames) / src_fps
    count = max(1, int(round(duration * dst_fps)))
    chosen = []
    for i in range(count):
        src_index = min(len(frames) - 1, int(round(i * src_fps / dst_fps)))
        chosen.append(frames[src_index])
    return chosen
