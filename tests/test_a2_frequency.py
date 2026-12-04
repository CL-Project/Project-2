"""Tests for the A2 frequency/OOV analysis.

The tercile split and the OOV accounting are the load-bearing pieces; both are
exercised on synthetic counts and vocabularies so no data is required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a2_frequency as a2  # noqa: E402


def test_assign_tercile_is_half_open():
    assert a2.assign_tercile(0, 10.0, 20.0) == "low"
    assert a2.assign_tercile(9, 10.0, 20.0) == "low"
    assert a2.assign_tercile(10, 10.0, 20.0) == "mid"
    assert a2.assign_tercile(19, 10.0, 20.0) == "mid"
    assert a2.assign_tercile(20, 10.0, 20.0) == "high"


def test_tercile_edges_match_percentiles():
    counts = {word: value for word, value in zip("abcdefghij", range(10))}
    low, high = a2.tercile_edges(counts, list("abcdefghij"))
    assert low == pytest.approx(np.percentile(np.arange(10), 100 / 3))
    assert high == pytest.approx(np.percentile(np.arange(10), 200 / 3))


def test_missing_word_counts_as_zero():
    counts = {"a": 100}
    low, high = a2.tercile_edges(counts, ["a", "b", "c"])
    # Two of three words are missing (count 0).  The 33rd percentile is 0, so a
    # zero count sits exactly on the low edge and the half-open rule puts it in
    # "mid"; a count above the 67th percentile is "high".
    assert low == 0.0
    assert 0.0 < high < 100
    assert a2.assign_tercile(100, low, high) == "high"


def _write_t1(directory: Path, system: str, ranks: dict[str, int], setting: str = "hi-en") -> None:
    frame = pd.DataFrame(
        {
            "query_id": list(ranks),
            "gold_ids": ['["g"]' for _ in ranks],
            "rank_of_best_gold": list(ranks.values()),
            "top1": [value <= 1 for value in ranks.values()],
            "top5": [value <= 5 for value in ranks.values()],
            "rr": [1.0 / value for value in ranks.values()],
            "n_candidates": [100 for _ in ranks],
        }
    )
    frame.to_csv(directory / f"t1_bli__{system}__{setting}.csv", index=False)


def test_bin_table_uses_common_queries(tmp_path, monkeypatch):
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(a2, "PER_ITEM_DIR", per_item)
    monkeypatch.setattr(a2, "SYSTEMS", ("w2v", "ft"))
    # w2v scores 4 queries, ft scores only 3 (one is excluded from its run).
    _write_t1(per_item, "w2v", {"w1": 1, "w2": 2, "w3": 1, "w4": 1})
    _write_t1(per_item, "ft", {"w1": 2, "w2": 1, "w3": 1})
    counts = {"w1": 1, "w2": 5, "w3": 50, "w4": 500}

    table = a2.bin_table(counts, n_boot=100, seed=1)
    # Every bin row must be over the 3 common queries, never 4.
    assert table["n_items"].max() <= 3
    # Each system must appear in every tercile that has members.
    for system in ("w2v", "ft"):
        block = table[table["system"] == system]
        assert set(block["bin"]) == {"low", "mid", "high"}


def test_bin_table_no_cvfreq_without_file(tmp_path, monkeypatch):
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(a2, "PER_ITEM_DIR", per_item)
    monkeypatch.setattr(a2, "SYSTEMS", ("w2v",))
    _write_t1(per_item, "w2v", {"a": 1, "b": 2, "c": 3})
    table = a2.bin_table({"a": 1, "b": 2, "c": 3}, n_boot=50, seed=1)
    assert "cvfreq_band" not in set(table["bin"])


def test_read_test_dictionary_merges_multiple_targets(tmp_path):
    path = tmp_path / "hi-en.5000-6500.txt"
    path.write_text("कल\tyesterday\nकल\ttomorrow\nआम\tmango\n", encoding="utf-8")
    entries = a2.read_test_dictionary(path)
    assert entries["कल"] == {"yesterday", "tomorrow"}
    assert entries["आम"] == {"mango"}


def test_oov_table_reports_source_and_target_rates(tmp_path, monkeypatch):
    """Source coverage is 1.0 by construction; the target side is where words drop."""
    muse = tmp_path / "muse"
    muse.mkdir()
    (muse / "hi-en.5000-6500.txt").write_text(
        "कल\tyesterday\nकल\ttomorrow\nआम\tmango\n", encoding="utf-8"
    )
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "candidates_hi.txt").write_text("कल\nआम\n", encoding="utf-8")
    # 'tomorrow' is missing from the shared English pool, 'mango' is present.
    (processed / "candidates_en.txt").write_text("yesterday\nmango\n", encoding="utf-8")
    monkeypatch.setattr(a2, "MUSE_DIR", muse)
    monkeypatch.setattr(a2, "PROCESSED", processed)
    # The system's native vocabulary holds every word; only the shared pool drops
    # 'tomorrow', so native coverage is 1.0 and shared coverage is 2/3.
    monkeypatch.setattr(
        a2, "vocabulary", lambda system, lang: {"कल", "आम", "yesterday", "tomorrow", "mango"}
    )
    monkeypatch.setattr(a2, "SYSTEMS", ("w2v",))

    table = a2.oov_table()
    row = table.iloc[0]
    assert row["src_native_rate"] == 1.0
    assert row["src_shared_rate"] == 1.0
    # 3 gold words total ('yesterday', 'tomorrow', 'mango'); 'tomorrow' is out of pool.
    assert row["n_gold_words"] == 3
    assert row["gold_native_rate"] == pytest.approx(1.0)
    assert row["gold_shared_rate"] == pytest.approx(2 / 3)
