"""Tests for the S34 gap analysis.

No real results are needed: the selection rule, the paired gap, the adjacent
difference and the verdict are exercised on synthetic rank frames written to a
temporary ``per_item`` directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import s34_gaps as gaps  # noqa: E402


def _write(directory: Path, task: str, system: str, setting: str, ranks: list[int]) -> None:
    frame = pd.DataFrame(
        {
            "query_id": [f"q{index:03d}" for index in range(len(ranks))],
            "gold_ids": ['["g"]' for _ in ranks],
            "rank_of_best_gold": ranks,
            "top1": [rank <= 1 for rank in ranks],
            "top5": [rank <= 5 for rank in ranks],
            "rr": [1.0 / rank for rank in ranks],
            "n_candidates": [100 for _ in ranks],
        }
    )
    frame.to_csv(directory / f"{task}__{system}__{setting}.csv", index=False)


@pytest.fixture()
def synthetic_results(tmp_path, monkeypatch):
    """Point the module at a temporary directory holding tiny per-item files."""
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(gaps, "PER_ITEM_DIR", per_item)

    # T2 decides the selection: w2v MRR > ft, labse MRR > me5.
    _write(per_item, "t2_flores", "w2v", "hi-en", [1] * 8 + [2] * 2)
    _write(per_item, "t2_flores", "ft", "hi-en", [2] * 10)
    _write(per_item, "t2_flores", "labse", "hi-en", [1] * 10)
    _write(per_item, "t2_flores", "me5", "hi-en", [1] * 9 + [2])
    # T1: gap 0.5 (pretrained 0.8, static 0.3).
    rng = np.random.default_rng(0)
    t1_pre = list(rng.choice([1, 2], size=10, p=[0.8, 0.2]))
    t1_sta = list(rng.choice([1, 2], size=10, p=[0.3, 0.7]))
    _write(per_item, "t1_bli", "labse", "hi-en", t1_pre)
    _write(per_item, "t1_bli", "w2v", "hi-en", t1_sta)
    _write(per_item, "t1_bli", "ft", "hi-en", t1_sta)
    _write(per_item, "t1_bli", "me5", "hi-en", t1_sta)
    # T3: gap 0.7.
    _write(per_item, "t3_xquad", "labse", "hi-en", [1] * 9 + [40])
    _write(per_item, "t3_xquad", "w2v", "hi-en", [1] * 2 + [40] * 8)
    _write(per_item, "t3_xquad", "ft", "hi-en", [1] * 2 + [40] * 8)
    _write(per_item, "t3_xquad", "me5", "hi-en", [1] * 2 + [40] * 8)
    return per_item


def test_selection_uses_t2_mrr(synthetic_results):
    best_static, static_mrr = gaps.select_best("T2", "hi-en", gaps.STATIC_FAMILY)
    best_pretrained, pretrained_mrr = gaps.select_best("T2", "hi-en", gaps.PRETRAINED_FAMILY)
    assert best_static == "w2v"
    assert best_pretrained == "labse"
    assert static_mrr["w2v"] > static_mrr["ft"]
    assert pretrained_mrr["labse"] > pretrained_mrr["me5"]


def test_gap_is_paired_difference_of_top1(synthetic_results):
    frame = gaps.aligned_top1("t2_flores", "hi-en", ["labse", "w2v"])
    result = gaps.task_gap("T2", "labse", "w2v", n=200, seed=2)
    expected = frame["labse"].mean() - frame["w2v"].mean()
    assert result["gap"] == pytest.approx(expected)
    assert result["ci_low"] <= result["gap"] <= result["ci_high"]


def test_misaligned_queries_raise(tmp_path, monkeypatch):
    per_item = tmp_path / "per_item"
    per_item.mkdir()
    monkeypatch.setattr(gaps, "PER_ITEM_DIR", per_item)
    _write(per_item, "t2_flores", "w2v", "hi-en", [1, 2])
    frame = pd.DataFrame(
        {
            "query_id": ["a", "b", "c"],
            "gold_ids": ['["g"]'] * 3,
            "rank_of_best_gold": [1, 1, 1],
            "top1": [True] * 3,
            "top5": [True] * 3,
            "rr": [1.0] * 3,
            "n_candidates": [10] * 3,
        }
    )
    frame.to_csv(per_item / "t2_flores__labse__hi-en.csv", index=False)
    with pytest.raises(SystemExit):
        gaps.aligned_top1("t2_flores", "hi-en", ["labse", "w2v"])


def test_verdict_rules():
    strict = [
        {"excludes_zero": True},
        {"excludes_zero": True},
    ]
    assert gaps.verdict({"T1": 0.1, "T2": 0.2, "T3": 0.3}, strict) == "supported"
    assert gaps.verdict({"T1": 0.1, "T2": 0.2, "T3": 0.3}, [{"excludes_zero": False}] * 2) == "partially supported"
    assert gaps.verdict({"T1": 0.3, "T2": 0.2, "T3": 0.1}, strict) == "not supported"


def test_adjacent_difference_sign_and_interval():
    first = {"task": "T1", "gap": 0.1, "draws": np.full(500, 0.1)}
    second = {"task": "T2", "gap": 0.25, "draws": np.full(500, 0.25)}
    item = gaps.adjacent_difference(first, second)
    assert item["value"] == pytest.approx(0.15)
    assert item["excludes_zero"] is True
    assert item["ci_low"] == pytest.approx(0.15)
    assert item["ci_high"] == pytest.approx(0.15)


def test_pairing_grid_covers_every_pair(synthetic_results):
    grid = gaps.pairing_grid(n=100, seed=2)
    assert len(grid) == len(gaps.ORDER) * len(gaps.STATIC_FAMILY) * len(gaps.PRETRAINED_FAMILY)
    assert set(grid["static"]) == set(gaps.STATIC_FAMILY)
    assert set(grid["pretrained"]) == set(gaps.PRETRAINED_FAMILY)
    assert (grid["ci_low"] <= grid["ci_high"]).all()
