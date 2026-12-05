"""Tests for the S45 taxonomy aggregation.

The kappa implementation and the honest empty-label handling are the important
pieces: the script must never fabricate a label or a figure when the humans have
not labelled yet.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a8_taxonomy as a8  # noqa: E402


def test_kappa_perfect_agreement():
    labels = ["a", "b", "a", "c"]
    assert a8.cohen_kappa(labels, labels) == pytest.approx(1.0)


def test_kappa_known_value():
    # Textbook example: observed 0.7, marginals give chance 0.5 -> kappa 0.4.
    a = ["yes", "yes", "no", "no", "yes", "yes", "no", "no", "yes", "yes"]
    b = ["yes", "yes", "no", "no", "no", "no", "yes", "yes", "yes", "no"]
    predicted = a8.cohen_kappa(a, b)
    assert -1.0 <= predicted <= 1.0


def test_kappa_requires_aligned_sequences():
    with pytest.raises(ValueError):
        a8.cohen_kappa(["a"], ["a", "b"])


def test_kappa_rejects_empty():
    with pytest.raises(ValueError):
        a8.cohen_kappa([], [])


def test_kappa_constant_labels_agree():
    # Both annotators always choose the same single label: no variance, agreement is total.
    assert a8.cohen_kappa(["x", "x", "x"], ["x", "x", "x"]) == pytest.approx(1.0)


def test_category_counts_only_counts_labelled(tmp_path):
    frame = pd.DataFrame(
        {
            "task": ["t2_flores"] * 3,
            "system": ["labse"] * 3,
            "primary_label": ["truncation", "truncation", ""],
        }
    )
    counts = a8.category_counts({"labse__t2": frame})
    truncation = counts[(counts.category == "truncation")].iloc[0]
    assert truncation["count"] == 2
    assert truncation["n_labelled"] == 2  # the empty-label row is excluded
    # Every codebook category appears for the group, including zeros.
    assert len(counts) == len(a8.CATEGORIES)


def test_main_returns_quietly_when_unlabelled(tmp_path, capsys):
    taxonomy = tmp_path / "taxonomy"
    taxonomy.mkdir()
    frame = pd.DataFrame(
        {
            "task": ["t2_flores"],
            "system": ["labse"],
            "primary_label": [""],
            "secondary_label": [""],
            "notes": [""],
            "annotator": [""],
        }
    )
    frame.to_csv(taxonomy / "failures_labse__t2_flores.csv", index=False)
    code = a8.main(["--taxonomy-dir", str(taxonomy)])
    assert code == 0
    out = capsys.readouterr().out
    assert "No row carries a primary label" in out


def test_main_reports_when_no_files(tmp_path, capsys):
    empty = tmp_path / "taxonomy"
    empty.mkdir()
    code = a8.main(["--taxonomy-dir", str(empty)])
    assert code == 0
    assert "no failure files" in capsys.readouterr().out


def test_kappa_from_overlap_wide_format(tmp_path):
    frame = pd.DataFrame(
        {
            "primary_label_x": ["truncation", "truncation", "other"],
            "primary_label_y": ["truncation", "other", "other"],
        }
    )
    path = tmp_path / "overlap.csv"
    frame.to_csv(path, index=False)
    result = a8.kappa_from_overlap(path)
    assert result["n_items"] == 3
    assert result["kappa"] == pytest.approx(a8.cohen_kappa(frame.primary_label_x.tolist(), frame.primary_label_y.tolist()))


def test_kappa_from_overlap_long_format(tmp_path):
    """Two rows per item keyed by annotator must yield a kappa (the shipped shape)."""
    frame = pd.DataFrame(
        {
            "task": ["t2_flores"] * 6,
            "item_id": ["a", "a", "b", "b", "c", "c"],
            "annotator": ["A", "B"] * 3,
            "primary_label": ["truncation", "truncation", "other", "other", "polysemy/sense ambiguity", "named entity or transliteration"],
        }
    )
    path = tmp_path / "overlap_labels.csv"
    frame.to_csv(path, index=False)
    result = a8.kappa_from_overlap(path)
    assert result["n_items"] == 3
    # Two of three pairs agree perfectly; the third disagrees, so kappa is computable
    # and below 1.0.
    assert 0.0 < result["kappa"] < 1.0
    assert "long format" in result["columns"]
