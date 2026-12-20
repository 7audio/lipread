"""Visual speech recognition (lip reading) pipeline.

This package is independent of the web UI so the same code can later be
called from a Linux desktop application.
"""

from vsr.pipeline import LipReader, RecognitionResult

__all__ = ["LipReader", "RecognitionResult"]
