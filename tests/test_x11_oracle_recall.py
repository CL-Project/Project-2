"""Tests for the X1.1 oracle and recall analysis.

The analysis must reproduce the logged Recall@1 exactly (it is the same
per-item data), must compute the oracle as the per-query minimum across systems,
and must refuse to compare systems scored on different query sets.
"""

import numpy as np
import pandas as pd
import pytest

from analysis.x11_oracle_recall import KS, aligned_ranks, load_ranks, recall_at, summarize


def write_per_item(directory, task, system, setting, ranks, start=0):
    frame = pd.DataFrame(
        {
            "query_id": [f"q{index + start}" for index in range(len(ranks))],
            "gold_ids": ['["g"]'] * len(ranks),
            "rank_of_best_gold": ranks,
            "top1": [rank <= 1 for rank in ranks],
            "top5": [rank <= 5 for rank in ranks],
            "rr": [1.0 / rank for rank in ranks],
            "n_candidates": [100] * len(ranks),
        }
    )
    path = directory / f"{task}__{system}__{setting}.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture()
def per_item_dir(tmp_path, monkeypatch):
    import analysis.x11_oracle_recall as module

    monkeypatch.setattr(module, "PER_ITEM_DIR", tmp_path)
    return tmp_path


def test_recall_at_is_the_fraction_at_or_above_k():
    ranks = np.array([1, 2, 5, 6, 100])
    assert recall_at(ranks, 1) == pytest.approx(1 / 5)
    assert recall_at(ranks, 5) == pytest.approx(3 / 5)
    assert recall_at(ranks, 100) == pytest.approx(1.0)


def test_oracle_is_the_per_query_minimum(per_item_dir):
    # Query 0: best rank 1 exists (b).  Query 1: best rank 2 (b).  Query 2: tie at 4.
    write_per_item(per_item_dir, "t3_xquad", "a", "hi-en", [3, 9, 4])
    write_per_item(per_item_dir, "t3_xquad", "b", "hi-en", [1, 2, 4])
    table = summarize("t3_xquad", "hi-en", ["a", "b"])

    oracle = table[(table.system == "oracle") & (table.k == 1)]
    assert oracle["value"].iloc[0] == pytest.approx(1 / 3)  # only query 0 is at rank 1
    assert table[(table.system == "a") & (table.k == 1)]["value"].iloc[0] == pytest.approx(0.0)
    assert table[(table.system == "b") & (table.k == 1)]["value"].iloc[0] == pytest.approx(1 / 3)

    # Queries 0 and 1 are won by b; query 2 is a strict tie, so no system wins it.
    wins = table[table.k == "wins"].set_index("system")["value"]
    assert wins["a"] == pytest.approx(0.0)
    assert wins["b"] == pytest.approx(2 / 3)
    assert wins["tie"] == pytest.approx(1 / 3)

    # The oracle never does worse than any system.
    for k in (1, 5):
        oracle_value = table[(table.system == "oracle") & (table.k == k)]["value"].iloc[0]
        for system in ("a", "b"):
            assert oracle_value >= table[(table.system == system) & (table.k == k)]["value"].iloc[0]


def test_mismatched_query_sets_are_rejected(per_item_dir):
    write_per_item(per_item_dir, "t3_xquad", "a", "hi-en", [3, 9])
    write_per_item(per_item_dir, "t3_xquad", "b", "hi-en", [1, 20, 30])
    with pytest.raises(SystemExit):
        aligned_ranks("t3_xquad", "hi-en", ["a", "b"])


def test_duplicate_query_ids_are_rejected(per_item_dir):
    path = write_per_item(per_item_dir, "t3_xquad", "a", "hi-en", [3, 9])
    frame = pd.read_csv(path)
    frame.loc[1, "query_id"] = frame.loc[0, "query_id"]
    frame.to_csv(path, index=False)
    with pytest.raises(SystemExit):
        load_ranks("t3_xquad", "a", "hi-en")


def test_ks_are_ascending():
    assert list(KS) == sorted(KS)
