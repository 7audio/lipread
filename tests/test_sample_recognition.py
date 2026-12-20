from pathlib import Path

import pytest

from vsr.decode import word_error_rate
from vsr.paths import SAMPLE_CLIP, SAMPLE_TRANSCRIPT, missing_assets
from vsr.pipeline import LipReader

ROOT = Path(__file__).resolve().parent.parent
GRID_CLIP = ROOT / "samples" / "grid_s1_bbaf2n.mp4"


pytestmark = pytest.mark.skipif(
    bool(missing_assets()) or not SAMPLE_CLIP.exists(),
    reason="model assets or sample clip are missing",
)


def test_lrs3_sample_is_recognized_from_video_only():
    reader = LipReader()
    try:
        result = reader.recognize_video(SAMPLE_CLIP)
    finally:
        reader.close()

    assert result.faces_detected >= 0.8 * result.frames
    assert result.text
    wer = word_error_rate(SAMPLE_TRANSCRIPT, result.text)
    # Greedy CTC on this public clip should stay close to the known sentence.
    assert wer <= 0.25, f"WER {wer:.2f}: {result.text!r} vs {SAMPLE_TRANSCRIPT!r}"


def test_grid_clip_still_runs_without_audio():
    if not GRID_CLIP.exists():
        pytest.skip("GRID sample is missing")
    reader = LipReader()
    try:
        result = reader.recognize_video(GRID_CLIP)
    finally:
        reader.close()
    assert result.frames > 0
    assert result.faces_detected > 0
