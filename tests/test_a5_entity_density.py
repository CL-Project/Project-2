"""Tests for the A5 entity-density analysis.

The bucket edges and the small-bin merge are tested directly; Stanza is not
invoked, since ``density_bin`` takes an already-computed density.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a5_entity_density as a5  # noqa: E402


def test_density_bins_are_half_open_on_the_right():
    assert a5.density_bin(0.0) == "0"
    assert a5.density_bin(0.01) == "(0,0.1]"
    assert a5.density_bin(0.10) == "(0,0.1]"
    assert a5.density_bin(0.11) == "(0.1,0.25]"
    assert a5.density_bin(0.25) == "(0.1,0.25]"
    assert a5.density_bin(0.26) == "(0.25,1]"
    assert a5.density_bin(1.0) == "(0.25,1]"


def test_small_bins_merge_upward():
    density = pd.DataFrame(
        {
            "pair_id": [f"p{index}" for index in range(10)],
            "bucket": ["0"] * 2 + ["(0,0.1]"] * 8,
        }
    )
    merged = a5.merge_bins(density)
    # The 2-sentence "0" bin is below MIN_BIN and folds into the next non-empty bin.
    assert set(merged["bucket_merged"]) == {"(0,0.1]"}


def test_large_bins_are_not_merged():
    density = pd.DataFrame(
        {
            "pair_id": [f"p{index}" for index in range(100)],
            "bucket": ["0"] * 50 + ["(0,0.1]"] * 50,
        }
    )
    merged = a5.merge_bins(density)
    assert set(merged["bucket_merged"]) == {"0", "(0,0.1]"}


def test_bin_table_scores_each_bucket(tmp_path, monkeypatch):
    density = pd.DataFrame(
        {
            "pair_id": [f"p{index}" for index in range(60)],
            "bucket": ["0"] * 30 + ["(0,0.1]"] * 30,
        }
    )
    metrics = {
        "w2v": pd.DataFrame(
            {
                "query_id": [f"p{index}" for index in range(60)],
                "top1": [1.0] * 60,
                "rr": [1.0] * 60,
            }
        )
    }
    table = a5.bin_table(density, metrics, n_boot=50, seed=1)
    assert set(table["bucket"]) == {"0", "(0,0.1]"}
    assert (table["Acc@1"] == 1.0).all()
    assert (table["n_items"] == 30).all()


def test_bin_table_merges_tiny_bins():
    density = pd.DataFrame(
        {
            "pair_id": ["p0", "p1", "p2"],
            "bucket": ["0", "0", "(0,0.1]"],
        }
    )
    metrics = {"w2v": pd.DataFrame({"query_id": ["p0", "p1"], "top1": [1.0, 0.0], "rr": [1.0, 0.5]})}
    table = a5.bin_table(density, metrics, n_boot=20, seed=1)
    # Both original bins hold fewer than MIN_BIN sentences, so "0" merges into
    # "(0,0.1]"; only p0 and p1 are scored, so n_items is 2.
    assert set(table["bucket"]) == {"(0,0.1]"}
    assert table["n_items"].iloc[0] == 2
    assert table["Acc@1"].iloc[0] == pytest.approx(0.5)
