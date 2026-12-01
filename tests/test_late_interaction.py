"""Tests for X3.4 late interaction scoring, on hand-computable fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis.x34_late_interaction import (  # noqa: E402
    default_idf,
    late_interaction_scores,
    ranks_from_scores,
)


def _scores(query_tokens, query_rows, document_words, similarity, idf=None, documents=10.0):
    return late_interaction_scores(
        query_tokens,
        query_rows,
        document_words,
        similarity,
        idf or {},
        documents,
    )


def test_score_is_the_weighted_sum_of_per_document_maxima():
    """One query word, two documents: the score is the max over each document."""
    similarity = np.asarray([[0.1, 0.9, 0.5]], dtype=np.float32)
    # Document 0 holds vocabulary ids 0 and 1 (max 0.9); document 1 holds id 2 (0.5).
    scores = _scores([["a"]], [[0]], [[0, 1], [2]], similarity)
    np.testing.assert_allclose(scores, [[0.9, 0.5]], atol=1e-6)


def test_maximum_is_taken_per_document_not_over_the_whole_pool():
    """A high-scoring word in another document must not lift this one."""
    similarity = np.asarray([[0.0, 1.0]], dtype=np.float32)
    scores = _scores([["a"]], [[0]], [[0], [1]], similarity)
    np.testing.assert_allclose(scores, [[0.0, 1.0]], atol=1e-6)


def test_weights_are_normalised_so_absolute_idf_scale_does_not_matter():
    """Scaling every IDF by a constant must not change the ranking or the scores."""
    similarity = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    base = _scores([["a", "b"]], [[0, 1]], [[0, 1]], similarity, idf={"a": 4.0, "b": 1.0})
    scaled = _scores([["a", "b"]], [[0, 1]], [[0, 1]], similarity, idf={"a": 40.0, "b": 10.0})
    np.testing.assert_allclose(base, scaled, atol=1e-6)
    # With equal weights each document holds one perfect and one zero match -> 0.5.
    equal = _scores([["a", "b"]], [[0, 1]], [[0], [1]], similarity, idf={"a": 1.0, "b": 1.0})
    np.testing.assert_allclose(equal, [[0.5, 0.5]], atol=1e-6)


def test_documents_without_vocabulary_words_score_zero():
    similarity = np.asarray([[0.7, 0.2]], dtype=np.float32)
    scores = _scores([["a"]], [[0]], [[], [0, 1]], similarity)
    np.testing.assert_allclose(scores, [[0.0, 0.7]], atol=1e-6)


def test_queries_without_vocabulary_words_score_zero_everywhere():
    similarity = np.asarray([[0.7]], dtype=np.float32)
    scores = _scores([[]], [[]], [[0]], similarity)
    np.testing.assert_allclose(scores, [[0.0]], atol=1e-6)


def test_idf_weights_change_the_contribution_but_stay_normalised():
    """A rare word carrying all the weight should dominate a common one."""
    similarity = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idf = {"a": 9.0, "b": 1.0}
    scores = _scores([["a", "b"]], [[0, 1]], [[0]], similarity, idf=idf)
    # Document 0 only contains word "a", so it gets 9/10 of the mass.
    np.testing.assert_allclose(scores, [[0.9]], atol=1e-6)


def test_unseen_words_get_the_largest_idf():
    assert default_idf(100.0) > np.log(1.0 + 100.0)


def test_ranks_are_one_based_and_count_strictly_better_documents():
    scores = np.asarray([[0.1, 0.9, 0.5], [0.9, 0.1, 0.2]], dtype=np.float32)
    ranks = ranks_from_scores(scores, [[1], [0]])
    np.testing.assert_array_equal(ranks, [1, 1])
    # Row 1's gold has score 0.2, beaten only by index 0 (0.9), so it is rank 2.
    ranks = ranks_from_scores(scores, [[0], [2]])
    np.testing.assert_array_equal(ranks, [3, 2])


def test_ranks_use_the_best_gold_when_several_are_relevant():
    scores = np.asarray([[0.1, 0.9, 0.5]], dtype=np.float32)
    ranks = ranks_from_scores(scores, [[0, 2]])
    assert ranks[0] == 2


def test_empty_document_pool_is_handled():
    similarity = np.asarray([[0.5]], dtype=np.float32)
    scores = _scores([["a"]], [[0]], [], similarity)
    assert scores.shape == (1, 0)


def test_score_inflates_with_document_length_by_construction():
    """The T3b finding: a longer document earns a larger max with no relevance change.

    This pins the mechanism rather than a bug: ``max_j`` over more words can only
    grow, so a document that pads its length with an irrelevant word still scores
    at least as high.  T3's homogeneous paragraph pool hides this; T3b's
    49-to-2,491-token pool does not (D48).
    """
    # "a" is a perfect match for the query; "b" is unrelated.
    similarity = np.asarray([[1.0, 0.0]], dtype=np.float32)
    short = _scores([["a"]], [[0]], [[0]], similarity)  # one word
    long_ = _scores([["a"]], [[0]], [[0, 1, 0, 1, 0]], similarity)  # padded
    assert long_[0, 0] >= short[0, 0]


def test_t3b_reports_at_ten_and_t3_at_five():
    """T3b is logged at 10, so X3.4 must emit Recall@10/MRR@10 to be comparable."""
    source = (Path(__file__).resolve().parents[1] / "analysis" / "x34_late_interaction.py").read_text()
    assert 'cut = 10 if args.task == "t3b_miracl" else 5' in source
