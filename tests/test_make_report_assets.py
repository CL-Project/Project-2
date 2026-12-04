"""Tests for the S46 report-asset generator.

The formatter and the ``--``-for-missing rule are the pieces that could silently
misreport a number, so they are tested directly on a synthetic results frame.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts import make_report_assets as mra  # noqa: E402


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["run_id", "task", "system", "setting", "metric", "value", "ci_low", "ci_high", "n_items"])


def test_fmt_cell_with_ci():
    row = pd.Series({"value": 0.5, "ci_low": 0.4, "ci_high": 0.6})
    assert mra.fmt_cell(row) == "0.500 [0.400, 0.600]"


def test_fmt_cell_without_ci():
    row = pd.Series({"value": 0.5, "ci_low": float("nan"), "ci_high": float("nan")})
    assert mra.fmt_cell(row) == "0.500"


def test_fmt_cell_missing_is_dashes():
    assert mra.fmt_cell(None) == "--"


def test_latest_takes_the_last_row():
    frame = _frame(
        [
            {"run_id": "1", "task": "t2_flores", "system": "labse", "setting": "hi-en", "metric": "Acc@1", "value": 0.9, "ci_low": 0.8, "ci_high": 0.95, "n_items": 10},
            {"run_id": "2", "task": "t2_flores", "system": "labse", "setting": "hi-en", "metric": "Acc@1", "value": 0.95, "ci_low": 0.9, "ci_high": 1.0, "n_items": 10},
        ]
    )
    row = mra.latest(frame, "t2_flores", "labse", "hi-en", "Acc@1")
    assert float(row["value"]) == pytest.approx(0.95)


def test_task_table_marks_missing_cells_with_dashes():
    frame = _frame(
        [
            {"run_id": "1", "task": "t1_bli", "system": "w2v", "setting": "hi-en", "metric": "P@1", "value": 0.4, "ci_low": 0.3, "ci_high": 0.5, "n_items": 100},
            # w2v has no P@5 row, so that cell must be dashes; the system itself is present.
        ]
    )
    text = mra.task_table(frame, mra.TASK_TABLES["t1"])
    assert "Word2Vec" in text
    assert "0.400 [0.300, 0.500]" in text
    assert text.count("--") >= 1
    assert "\\toprule" in text and "\\bottomrule" in text


def test_task_table_contains_no_unformatted_nan():
    frame = _frame(
        [
            {"run_id": "1", "task": "t2_flores", "system": "labse", "setting": "hi-en", "metric": "Acc@1", "value": 1.0, "ci_low": 1.0, "ci_high": 1.0, "n_items": 2009},
        ]
    )
    text = mra.task_table(frame, mra.TASK_TABLES["t2"])
    assert "nan" not in text.lower()
