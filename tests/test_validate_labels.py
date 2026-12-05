"""Tests for the S44 label validator.

The validator must accept valid codebook categories, reject an unknown one, and
never require labels to exist (an unlabelled file is a valid intermediate state).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a8_taxonomy as a8  # noqa: E402
from analysis.taxonomy import validate_labels as v  # noqa: E402


def _write(path: Path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def _row(primary="", secondary="", notes="", annotator=""):
    return {
        "task": "t3_xquad",
        "item_id": "x",
        "query_hi": "q",
        "primary_label": primary,
        "secondary_label": secondary,
        "notes": notes,
        "annotator": annotator,
    }


def test_valid_categories_pass(tmp_path):
    path = tmp_path / "overlap_labels.csv"
    _write(path, [_row("truncation", "polysemy/sense ambiguity", "", "A")])
    assert v.validate_frame(path) == []


def test_unknown_category_is_rejected(tmp_path):
    path = tmp_path / "labelling_worklist.csv"
    _write(path, [_row("made up label", "", "", "B")])
    problems = v.validate_frame(path)
    assert any("not in codebook" in problem for problem in problems)


def test_labelled_row_without_annotator_is_flagged(tmp_path):
    path = tmp_path / "failures_x__t2.csv"
    _write(path, [_row("truncation", "", "", "")])
    problems = v.validate_frame(path)
    assert any("annotator is empty" in problem for problem in problems)


def test_unlabelled_file_is_valid(tmp_path):
    path = tmp_path / "labelling_worklist.csv"
    _write(path, [_row("", "", "", "")])
    assert v.validate_frame(path) == []


def test_all_codebook_categories_are_accepted(tmp_path):
    rows = [_row(category, "", "", "A") for category in a8.CATEGORIES]
    path = tmp_path / "overlap_labels.csv"
    _write(path, rows)
    assert v.validate_frame(path) == []
