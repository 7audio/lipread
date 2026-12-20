import numpy as np

from vsr.decode import greedy_ctc_decode, word_error_rate


TOKENS = ["<blank>", "<unk>", "▁BIN", "▁BLUE", "S", "<eos>"]


def test_greedy_ctc_collapses_repeats_and_blanks():
    # frames: blank, BIN, BIN, blank, BLUE, BLUE, eos
    ids = [0, 2, 2, 0, 3, 3, 5]
    log_probs = np.full((len(ids), len(TOKENS)), -10.0)
    for t, token_id in enumerate(ids):
        log_probs[t, token_id] = 0.0
    assert greedy_ctc_decode(log_probs, TOKENS) == "BIN BLUE"


def test_word_error_rate_ignores_case_and_punctuation():
    assert word_error_rate("Bin blue at F two now.", "BIN BLUE AT F TWO NOW") == 0.0
    assert word_error_rate("bin blue at f two now", "bin blue at f three now") == 1 / 6
