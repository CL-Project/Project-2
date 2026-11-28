"""Tests for the X1.5 ft_ref decomposition helpers.

The seed-dictionary diagnostic is the part that can silently lie: it must score
pairs only when both sides are in the vocabulary, and it must never report
accuracy for a dictionary it could not evaluate.
"""

import numpy as np
import pytest

from analysis.x15_decompose_ft_ref import seed_accuracy


class ToyVectors:
    """Minimal ``KeyedVectors`` stand-in: membership via ``in`` and indexing."""

    def __init__(self, mapping):
        self._mapping = {key: np.asarray(value, dtype=np.float32) for key, value in mapping.items()}

    def __contains__(self, key):
        return key in self._mapping

    def __getitem__(self, key):
        return self._mapping[key]


def test_perfect_seed_dictionary_scores_one():
    hindi = ToyVectors({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    english = ToyVectors({"A": [1.0, 0.0], "B": [0.0, 1.0]})
    accuracy, n_used = seed_accuracy(hindi, english, [("a", "A"), ("b", "B")])
    assert accuracy == pytest.approx(1.0)
    assert n_used == 2


def test_swapped_dictionary_scores_zero():
    hindi = ToyVectors({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    english = ToyVectors({"A": [1.0, 0.0], "B": [0.0, 1.0]})
    accuracy, _ = seed_accuracy(hindi, english, [("a", "B"), ("b", "A")])
    assert accuracy == pytest.approx(0.0)


def test_out_of_vocabulary_pairs_are_dropped_not_counted():
    hindi = ToyVectors({"a": [1.0, 0.0]})
    english = ToyVectors({"A": [1.0, 0.0]})
    accuracy, n_used = seed_accuracy(hindi, english, [("a", "A"), ("zzz", "A"), ("a", "ZZZ")])
    assert n_used == 1
    assert accuracy == pytest.approx(1.0)


def test_no_usable_pairs_returns_nan_rather_than_a_fake_score():
    hindi = ToyVectors({})
    english = ToyVectors({})
    accuracy, n_used = seed_accuracy(hindi, english, [("a", "A")])
    assert np.isnan(accuracy)
    assert n_used == 0
