"""Tests for the X1.3 length control.

The bucket edges must cover every paragraph the pool can contain, and a bucket
label must be stable at the edges (a paragraph of exactly 75 tokens belongs to
the second bucket, not both).
"""

import numpy as np
import pandas as pd
import pytest

from analysis.x13_length_control import BUCKETS, bucket_label


def test_bucket_edges_are_contiguous_and_ascending():
    for (low, high), (next_low, _) in zip(BUCKETS, BUCKETS[1:]):
        assert high == next_low
    assert all(low < high for low, high in BUCKETS)


def test_bucket_label_picks_the_half_open_interval():
    assert bucket_label(25) == "[25,75)"
    assert bucket_label(74) == "[25,75)"
    assert bucket_label(75) == "[75,125)"
    assert bucket_label(124) == "[75,125)"
    assert bucket_label(250) == "[250,10000)"


def test_bucket_label_covers_the_pool_bounds():
    """The pool is 25..575 tokens (hi gold max), so every value must land somewhere."""
    for tokens in (25, 28, 100, 250, 509, 575):
        assert bucket_label(tokens).startswith("[") or bucket_label(tokens).startswith("<")


def test_every_pool_paragraph_maps_to_a_bucket():
    """No real paragraph may fall through to the fallback label."""
    from pathlib import Path

    from analysis.x13_length_control import load_lengths

    for language in ("hi", "en"):
        path = Path(__file__).resolve().parents[1] / "data" / "processed" / f"t3_pool_{language}.jsonl"
        if not path.exists():
            pytest.skip("T3 pool not built in this checkout")
        lengths = load_lengths(language)
        labels = {bucket_label(value) for value in lengths.values()}
        assert labels <= {bucket_label(low) for low, _ in BUCKETS}
