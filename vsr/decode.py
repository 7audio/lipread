"""Greedy CTC decoding for the Auto-AVSR SentencePiece vocabulary."""

from __future__ import annotations

from typing import Sequence

import numpy as np

BLANK_ID = 0


def greedy_ctc_decode(log_probs: np.ndarray, tokens: Sequence[str]) -> str:
    """Collapse a [T, vocab] CTC log-prob tensor into uppercase text.

    Blank is index 0. The last index is the end-of-sequence token. Repeated
    labels are collapsed, matching the reference Auto-AVSR CTC path.
    """
    if log_probs.ndim != 2:
        raise ValueError(f"expected [T, vocab] log-probs, got shape {log_probs.shape}")
    if log_probs.shape[1] != len(tokens):
        raise ValueError(
            f"vocab size mismatch: log-probs have {log_probs.shape[1]} classes, "
            f"tokens.json has {len(tokens)}"
        )

    eos_id = len(tokens) - 1
    ids: list[int] = []
    prev: int | None = None
    for raw in log_probs.argmax(axis=-1):
        token_id = int(raw)
        if token_id != prev and token_id not in (BLANK_ID, eos_id):
            piece = tokens[token_id]
            if not (piece.startswith("<") and piece.endswith(">")):
                ids.append(token_id)
        prev = token_id

    text = "".join(tokens[i] for i in ids).replace("▁", " ").strip()
    return " ".join(text.split())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate after lowercasing and stripping punctuation."""
    ref = _normalize_words(reference)
    hyp = _normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def _normalize_words(text: str) -> list[str]:
    cleaned = []
    for raw in text.lower().replace("-", " ").split():
        word = "".join(ch for ch in raw if ch.isalnum() or ch == "'")
        if word:
            cleaned.append(word)
    return cleaned


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            insert = current[j - 1] + 1
            delete = prev[j] + 1
            replace = prev[j - 1] + (ref_word != hyp_word)
            current.append(min(insert, delete, replace))
        prev = current
    return prev[-1]
