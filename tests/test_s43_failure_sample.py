"""Tests for the S43 failure sampling.

Sampling and the overlap construction are pure functions over per-item frames;
they are tested on synthetic data.  The best-system rule and the text lookup are
not exercised here because they depend on the real logged runs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import s43_failure_sample as s43  # noqa: E402


def _write(directory: Path, task: str, system: str, setting: str, ranks: dict[str, int]) -> None:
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
    frame.to_csv(directory / f"{task}__{system}__{setting}.csv", index=False)


def test_sampling_selects_only_failures(tmp_path, monkeypatch):
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(s43, "PER_ITEM_DIR", per_item)
    ranks = {"q1": 1, "q2": 3, "q3": 1, "q4": 7, "q5": 2}
    _write(per_item, "t2_flores", "labse", "hi-en", ranks)
    corpus = {qid: {"hi": f"hi-{qid}", "en": f"en-{qid}"} for qid in ranks}

    sample = s43.sample_failures(
        "labse", "t2_flores", "hi-en", n_sample=10, seed=1, corpus=corpus, pool_text=None, similarities=None
    )
    assert set(sample["item_id"]) == {"q2", "q4", "q5"}
    assert (sample["gold_rank"] > 1).all()
    for column in s43.LABEL_COLUMNS:
        assert (sample[column] == "").all()


def test_sampling_is_bounded_and_seeded(tmp_path, monkeypatch):
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(s43, "PER_ITEM_DIR", per_item)
    ranks = {f"q{index}": 5 for index in range(100)}
    _write(per_item, "t2_flores", "labse", "hi-en", ranks)
    corpus = {qid: {"hi": "h", "en": "e"} for qid in ranks}

    first = s43.sample_failures(
        "labse", "t2_flores", "hi-en", n_sample=10, seed=7, corpus=corpus, pool_text=None, similarities=None
    )
    second = s43.sample_failures(
        "labse", "t2_flores", "hi-en", n_sample=10, seed=7, corpus=corpus, pool_text=None, similarities=None
    )
    assert len(first) == 10
    assert list(first["item_id"]) == list(second["item_id"])


def test_no_failures_returns_empty(tmp_path, monkeypatch):
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(s43, "PER_ITEM_DIR", per_item)
    _write(per_item, "t2_flores", "la bse".replace(" ", ""), "hi-en", {"q1": 1, "q2": 1})
    sample = s43.sample_failures(
        "labse", "t2_flores", "hi-en", n_sample=10, seed=1, corpus={}, pool_text=None, similarities=None
    )
    assert sample.empty


def test_overlap_uses_shared_items_when_enough():
    # 20+ items seen by both systems: the overlap is the shared set.
    static = pd.DataFrame({"task": ["t2_flores"] * 25, "item_id": [f"q{i}" for i in range(25)]})
    pretrained = pd.DataFrame({"task": ["t2_flores"] * 25, "item_id": [f"q{i}" for i in range(25)]})
    overlap = s43.build_overlap({"static": static, "pretrained": pretrained}, seed=1, size=20)
    assert len(overlap) == 20
    assert (overlap["shared_between"] == "two_or_more_systems").all()


def test_overlap_falls_back_to_union_when_scarce():
    # Only two shared items, below the 20 requested: use a union draw and say so.
    static = pd.DataFrame({"task": ["t2_flores"] * 3, "item_id": ["a", "b", "c"]})
    pretrained = pd.DataFrame({"task": ["t2_flores"] * 3, "item_id": ["a", "b", "z"]})
    overlap = s43.build_overlap({"static": static, "pretrained": pretrained}, seed=1, size=10)
    assert len(overlap) == 4  # union of {a,b,c,z}
    assert overlap["shared_between"].str.startswith("fallback_union_draw").all()
