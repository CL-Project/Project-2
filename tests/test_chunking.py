"""Tests for the X2.5 chunking helpers.

The reduction step is where chunking can silently go wrong: a paragraph's score
must come from its **own** chunks and nothing else, and a single-chunk paragraph
must reduce to itself under every reduction rule.
"""

import numpy as np
import pytest

from analysis.x25_chunking import bucketise, chunk_paragraphs, reduce_chunks


def test_chunk_paragraphs_splits_on_sentence_boundaries():
    """``sentence_split`` strips the terminator, so chunks are joined without it."""
    chunks, slices = chunk_paragraphs(["One. Two. Three."], "en", window=1)
    assert chunks == ["One", "Two", "Three"]
    assert slices[0].tolist() == [0, 1, 2]


def test_chunk_paragraphs_groups_two_sentences():
    chunks, slices = chunk_paragraphs(["One. Two. Three."], "en", window=2)
    assert chunks == ["One Two", "Three"]
    assert slices[0].tolist() == [0, 1]


def test_chunk_paragraphs_handles_hindi_danda():
    chunks, _ = chunk_paragraphs(["पहला वाक्य। दूसरा वाक्य।"], "hi", window=1)
    assert len(chunks) == 2
    assert chunks[0] == "पहला वाक्य"


def test_chunk_paragraphs_never_returns_an_empty_pool_entry():
    """A paragraph with no sentence terminator still yields exactly one chunk."""
    chunks, slices = chunk_paragraphs(["no terminator here"], "en", window=2)
    assert len(chunks) == 1
    assert slices[0].tolist() == [0]


def test_slices_cover_only_each_paragraphs_own_chunks():
    chunks, slices = chunk_paragraphs(["A. B.", "C."], "en", window=1)
    assert len(chunks) == 3
    assert slices[0].tolist() == [0, 1]
    assert slices[1].tolist() == [2]


def test_reduce_chunks_max_takes_the_best_chunk():
    scores = np.array([[0.1, 0.9, 0.5]], dtype=np.float32)
    slices = [np.array([0, 1]), np.array([2])]
    reduced = reduce_chunks(scores, slices, how="max")
    np.testing.assert_allclose(reduced[0], [0.9, 0.5], atol=1e-6)


def test_reduce_chunks_top2_averages_the_two_best():
    scores = np.array([[0.1, 0.9, 0.5]], dtype=np.float32)
    reduced = reduce_chunks(scores, [np.array([0, 1, 2])], how="top2")
    assert reduced[0, 0] == pytest.approx(0.7)


def test_reduce_chunks_top2_of_a_single_chunk_is_that_chunk():
    scores = np.array([[0.4]], dtype=np.float32)
    assert reduce_chunks(scores, [np.array([0])], how="top2")[0, 0] == pytest.approx(0.4)


def test_reduce_chunks_rejects_an_unknown_reduction():
    with pytest.raises(ValueError, match="unknown reduction"):
        reduce_chunks(np.zeros((1, 2), dtype=np.float32), [np.array([0])], how="median")


def test_reduction_is_per_row_and_per_paragraph():
    """Two queries and two paragraphs must not leak chunks across each other."""
    scores = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    reduced = reduce_chunks(scores, [np.array([0]), np.array([1])], how="max")
    np.testing.assert_allclose(reduced, scores, atol=1e-6)


def test_bucketise_covers_the_pool_range():
    labels = bucketise(np.array([25, 74, 75, 124, 125, 250, 509]))
    assert labels.tolist() == [
        "[0,75)",
        "[0,75)",
        "[75,125)",
        "[75,125)",
        "[125,175)",
        "[250,1000000000)",
        "[250,1000000000)",
    ]
