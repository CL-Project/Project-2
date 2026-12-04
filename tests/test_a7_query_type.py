"""Tests for the A7 query-type analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a7_query_type as a7  # noqa: E402


def test_question_type_reads_the_leading_question_word():
    assert a7.question_type("कितने अंक दिए?") == "quantity"
    assert a7.question_type("कब हुआ था?") == "time"
    assert a7.question_type("कौन गया?") == "person"
    assert a7.question_type("क्या यह सही है?") == "yes/no or what"


def test_question_type_other_when_no_question_word():
    assert a7.question_type("भारत की राजधानी दिल्ली है।") == "other"


def test_length_bucket_edges():
    assert a7.length_bucket(0) == "[0,8)"
    assert a7.length_bucket(7) == "[0,8)"
    assert a7.length_bucket(8) == "[8,12)"
    assert a7.length_bucket(12) == "[12,16)"
    assert a7.length_bucket(16) == "[16,10000)"


def test_bucket_table_scores_each_bucket():
    questions = pd.DataFrame(
        {
            "qid": ["a", "b", "c", "d"],
            "qtype": ["time", "time", "quantity", "quantity"],
            "length_bucket": ["[0,8)", "[0,8)", "[8,12)", "[8,12)"],
        }
    )
    ranks = {"w2v": pd.Series([1, 2, 1, 1], index=["a", "b", "c", "d"])}
    table = a7.bucket_table(questions, ranks, n_boot=50, seed=1)
    qtype = table[table["group"] == "qtype"].set_index("bucket")
    assert qtype.loc["time", "Recall@1"] == pytest.approx(0.5)
    assert qtype.loc["quantity", "Recall@1"] == pytest.approx(1.0)
    length = table[table["group"] == "length"]
    assert set(length["bucket"]) == {"[0,8)", "[8,12)"}
