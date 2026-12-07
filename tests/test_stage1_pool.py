"""Stage-1 pool helpers (no private data needed)."""

from ktide.train_data.stage1_pool import LeakIndex, norm


def test_leak_index_finds_near_duplicates_only():
    index = LeakIndex(["What is the vanishing gradient problem?", "BPE merges symbol pairs"])
    assert index.max_dice("What is the vanishing gradient problem") >= 0.8
    assert index.max_dice("How does dropout regularize a network?") < 0.8


def test_norm_ignores_case_and_punctuation():
    assert norm("Define Epoch, and Batch!") == norm("define epoch and batch")
