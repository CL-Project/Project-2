"""Tests for hybrid fusion (X2.4).

Fusion is easy to get subtly wrong in ways that inflate results, so these pin the
properties that matter: ranks are 1-based and tie-broken consistently, z-scoring
is per query (not global), weights are normalised, and mismatched pools are
rejected rather than silently fused.
"""

import numpy as np
import pytest

from src.fusion import (
    FusionComponent,
    combine,
    fuse,
    ranks_of,
    rrf,
    zscore_fusion,
)


def test_ranks_of_are_one_based_and_ordered():
    scores = np.array([[0.1, 0.9, 0.5]], dtype=np.float32)
    assert ranks_of(scores).tolist() == [[3, 1, 2]]


def test_ranks_of_break_ties_by_smaller_index():
    scores = np.array([[0.5, 0.5, 0.1]], dtype=np.float32)
    assert ranks_of(scores).tolist() == [[1, 2, 3]]


def test_rrf_of_one_component_orders_like_that_component():
    scores = np.array([[0.1, 0.9, 0.5], [0.9, 0.1, 0.5]], dtype=np.float32)
    fused = rrf([scores, scores])
    assert np.argmax(fused[0]) == 1
    assert np.argmax(fused[1]) == 0


def test_rrf_is_the_documented_formula():
    """RRF is exactly ``sum_i w_i / (k + rank_i)``; this pins the arithmetic."""
    left = np.array([[0.9, 0.5, 0.1]], dtype=np.float32)   # ranks 1,2,3
    right = np.array([[0.1, 0.5, 0.9]], dtype=np.float32)  # ranks 3,2,1
    fused = rrf([left, right], k=1)
    # Candidate 0: ranks 1 and 3 -> (1/2 + 1/4)/2.  Candidate 1: 2 and 2 -> 2 * (1/3)/2.
    expected = [(1 / 2 + 1 / 4) / 2, (1 / 3 + 1 / 3) / 2, (1 / 4 + 1 / 2) / 2]
    np.testing.assert_allclose(fused[0], expected, rtol=0, atol=1e-6)


def test_rrf_prefers_a_candidate_both_components_rank_first():
    """Being 1st in both components beats being 1st in one and 5th in the other."""
    left = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]], dtype=np.float32)  # ranks 1..6
    right = np.array([[0.9, 0.1, 0.2, 0.3, 0.4, 0.5]], dtype=np.float32)  # candidate 0 first
    fused = rrf([left, right], k=1)
    assert np.argmax(fused[0]) == 0


def test_rrf_larger_k_flattens_the_top_rank_advantage():
    left = np.array([[0.9, 0.5, 0.1]], dtype=np.float32)
    right = np.array([[0.9, 0.1, 0.5]], dtype=np.float32)
    sharp = rrf([left, right], k=1)
    flat = rrf([left, right], k=1000)
    # With a large k the spread between candidates shrinks towards zero.
    assert np.ptp(sharp) > np.ptp(flat)


def test_rrf_rejects_a_bad_k():
    scores = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="k must be >= 1"):
        rrf([scores, scores], k=0)


def test_zscore_is_computed_per_query():
    """A component with a large global scale must not dominate."""
    wide = np.array([[0.0, 100.0, 200.0]], dtype=np.float32)
    narrow = np.array([[0.0, 0.001, 0.002]], dtype=np.float32)
    fused = zscore_fusion([wide, narrow])
    # Both components order candidates identically, so fusion must too.
    assert np.argmax(fused[0]) == 2
    assert np.argmin(fused[0]) == 0


def test_zscore_standardises_each_row_separately():
    # Row 0 has a wide spread, row 1 a narrow one; each must be standardised.
    scores = np.array([[0.0, 10.0], [0.0, 1.0]], dtype=np.float32)
    standardised = zscore_fusion([scores, scores], weights=[1.0, 0.0])
    np.testing.assert_allclose(standardised[:, 1], [1.0, 1.0], atol=1e-5)


def test_constant_component_contributes_nothing():
    constant = np.zeros((1, 3), dtype=np.float32)
    informative = np.array([[0.1, 0.9, 0.5]], dtype=np.float32)
    fused = zscore_fusion([constant, informative])
    assert np.argmax(fused[0]) == 1


def test_weights_are_normalised_and_respected():
    left = np.array([[0.9, 0.1]], dtype=np.float32)
    right = np.array([[0.1, 0.9]], dtype=np.float32)
    left_only = zscore_fusion([left, right], weights=[1.0, 0.0])
    right_only = zscore_fusion([left, right], weights=[0.0, 1.0])
    assert np.argmax(left_only[0]) == 0
    assert np.argmax(right_only[0]) == 1


def test_weights_must_match_the_component_count():
    scores = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="weights for"):
        zscore_fusion([scores, scores], weights=[1.0])


def test_zero_weight_sum_is_rejected():
    scores = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="must not sum to zero"):
        zscore_fusion([scores, scores], weights=[0.0, 0.0])


def test_mismatched_pools_are_rejected():
    """Fusing runs over differently sized pools would be meaningless."""
    left = np.zeros((2, 3), dtype=np.float32)
    right = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="differently sized pools"):
        rrf([left, right])


def test_fusion_needs_two_components():
    with pytest.raises(ValueError, match="at least two"):
        rrf([np.zeros((1, 2), dtype=np.float32)])


def test_non_finite_scores_are_rejected():
    left = np.array([[0.0, np.nan]], dtype=np.float32)
    right = np.array([[0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        rrf([left, right])


def test_fuse_dispatches_and_validates_the_method():
    scores = [np.zeros((1, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.float32)]
    fuse(scores, method="rrf")
    fuse(scores, method="zscore")
    with pytest.raises(ValueError, match="unknown fusion method"):
        fuse(scores, method="magic")


def test_combine_requires_unique_names():
    scores = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="duplicate component names"):
        combine([FusionComponent("a", scores), FusionComponent("a", scores)])


def test_fusion_preserves_the_shape():
    left = np.random.default_rng(0).random((5, 7)).astype(np.float32)
    right = np.random.default_rng(1).random((5, 7)).astype(np.float32)
    assert rrf([left, right]).shape == (5, 7)
    assert zscore_fusion([left, right]).shape == (5, 7)
