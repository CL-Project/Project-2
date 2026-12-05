"""Tests for the S44 taxonomy preparation (worklist and overlap sheets).

The prep step must not assign labels, must not drop a failure, and must keep the
overlap items out of the worklist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import s44_taxonomy_prep as prep  # noqa: E402


def _frame(rows):
    return pd.DataFrame(rows)


def test_split_keeps_overlap_out_of_worklist():
    failures = _frame(
        [
            {"task": "t2_flores", "item_id": "a"},
            {"task": "t2_flores", "item_id": "b"},
            {"task": "t3_xquad", "item_id": "c"},
            {"task": "t3_xquad", "item_id": "d"},
        ]
    )
    overlap = _frame([{"task": "t2_flores", "item_id": "a"}])
    overlap_items, remaining = prep.split_overlap_and_rest(failures, overlap)
    assert set(overlap_items["item_id"]) == {"a"}
    assert set(remaining["item_id"]) == {"b", "c", "d"}


def test_split_drops_no_failure():
    failures = _frame([{"task": "t", "item_id": f"i{n}"} for n in range(10)])
    overlap = _frame([{"task": "t", "item_id": "i0"}, {"task": "t", "item_id": "i1"}])
    overlap_items, remaining = prep.split_overlap_and_rest(failures, overlap)
    combined = set(overlap_items["item_id"]) | set(remaining["item_id"])
    assert combined == set(failures["item_id"])
    assert len(overlap_items) + len(remaining) == len(failures)


def test_long_overlap_has_one_block_per_annotator_with_empty_labels():
    items = _frame([{"task": "t", "item_id": "a"}, {"task": "t", "item_id": "b"}])
    long = prep.long_overlap(items, ("A", "B"))
    assert len(long) == 4  # 2 items x 2 annotators
    assert set(long["annotator"]) == {"A", "B"}
    for column in prep.LABEL_COLUMNS:
        if column == "annotator":
            continue
        assert (long[column] == "").all()
    # Each annotator sees every item exactly once.
    for annotator in ("A", "B"):
        block = long[long["annotator"] == annotator]
        assert set(block["item_id"]) == {"a", "b"}


def test_load_failures_rejects_missing_label_columns(tmp_path):
    directory = tmp_path
    _frame([{"task": "t", "item_id": "a"}]).to_csv(directory / "failures_x__t2.csv", index=False)
    with pytest.raises(SystemExit):
        prep.load_failures(directory)
