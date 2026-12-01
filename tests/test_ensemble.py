"""Tests for the X3.5 static-ensemble helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis.x35_ensemble import rank_from_block  # noqa: E402


def test_rank_counts_strictly_better_documents_only():
    block = np.asarray([[0.5, 0.9, 0.5]], dtype=np.float32)
    # Two documents tie at 0.5, so the gold at index 0 is rank 2 (only 0.9 beats it).
    np.testing.assert_array_equal(rank_from_block(block, [[0]]), [2])


def test_rank_uses_the_best_gold_when_several_are_relevant():
    block = np.asarray([[0.1, 0.9, 0.8]], dtype=np.float32)
    np.testing.assert_array_equal(rank_from_block(block, [[0, 2]]), [2])


def test_rank_is_one_when_gold_is_the_maximum():
    block = np.asarray([[0.9, 0.1]], dtype=np.float32)
    np.testing.assert_array_equal(rank_from_block(block, [[0]]), [1])


def test_ensemble_weight_is_selected_on_selection_folds_not_the_heldout_one():
    """The logged value must be the held-out fold, never the selection score.

    X3.1 forbids reporting a number measured on the data the weight was chosen
    from, so this pins the direction of the reported value.
    """
    source = (REPO_ROOT / "analysis" / "x35_ensemble.py").read_text(encoding="utf-8")
    assert '"value": float(chosen.heldout_p1)' in source
    assert '"value": float(chosen.selection_p1)' not in source
