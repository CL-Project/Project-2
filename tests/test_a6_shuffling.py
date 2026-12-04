"""Tests for the A6 shuffling analysis.

The load-bearing properties are order invariance of the query transformations
and the exact-zero requirement for bag-of-words systems, both testable without
any model or data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a6_shuffling as a6  # noqa: E402


def test_original_is_unchanged():
    texts = ["मैं कल दिल्ली गया था।"]
    assert a6.requery(texts, "hi", "original") == texts


def test_rejoined_keeps_the_token_multiset():
    text = "मैं कल दिल्ली गया था।"
    rejoined = a6.requery([text], "hi", "rejoined")[0]
    assert a6.same_multiset(text, rejoined, "hi")


def test_shuffled_keeps_the_multiset_but_changes_order():
    text = "one two three four five six seven"
    shuffled = a6.requery([text], "en", "shuffled", seed=1)[0]
    assert a6.same_multiset(text, shuffled, "en")
    assert shuffled != " ".join(a6.tokenize(text, "en")) or len(text.split()) == 1


def test_shuffled_is_deterministic_for_a_seed():
    texts = ["एक दो तीन चार पाँच छह सात"]
    first = a6.requery(texts, "hi", "shuffled", seed=3)
    second = a6.requery(texts, "hi", "shuffled", seed=3)
    assert first == second


def test_different_seeds_give_different_orders():
    texts = ["one two three four five six seven eight nine ten"]
    a = a6.requery(texts, "en", "shuffled", seed=0)[0]
    b = a6.requery(texts, "en", "shuffled", seed=1)[0]
    assert a != b or len(a.split()) == 1


def test_unknown_condition_raises():
    with pytest.raises(ValueError):
        a6.requery(["x"], "en", "sorted")


def test_shuffle_effect_is_zero_for_identical_conditions():
    """A system whose shuffled ranks equal its re-joined ranks has effect exactly 0."""
    ranks = np.array([1, 1, 2, 5, 40, 3], dtype=np.int64)
    blocks = {
        "w2v": {
            "original": ranks,
            "rejoined": ranks,
            "shuffled_mean": a6._top1(ranks),
        }
    }
    table = a6.shuffle_effect_table(blocks, n_boot=100, seed=1)
    assert table["shuffle_effect"].iloc[0] == pytest.approx(0.0)
    assert table["shuffle_ci_low"].iloc[0] == pytest.approx(0.0)
    assert table["shuffle_ci_high"].iloc[0] == pytest.approx(0.0)
    assert bool(table["bag_of_words"].iloc[0]) is True


def test_shuffle_effect_is_negative_when_shuffling_hurts():
    rejoined = np.array([1, 1, 1, 1], dtype=np.int64)
    blocks = {
        "labse": {
            "original": rejoined,
            "rejoined": rejoined,
            "shuffled_mean": np.array([0.0, 0.0, 0.0, 0.0]),
        }
    }
    table = a6.shuffle_effect_table(blocks, n_boot=200, seed=1)
    assert table["shuffle_effect"].iloc[0] < 0
    assert table["shuffle_ci_high"].iloc[0] <= 0
    assert bool(table["bag_of_words"].iloc[0]) is False
