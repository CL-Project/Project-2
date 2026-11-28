"""Tests for the X1.7 T3b overlap measurement.

The measurement must flag verbatim reuse and must not flag text that merely
resembles it, and the overlap rule must be the S28 8-token shingle.
"""

import pytest

from analysis.x17_t3b_overlap import overlap_rate
from src.tasks.xquad import token_shingles
from src.textproc import tokenize


def reference_from(text):
    return token_shingles(tokenize(text, "hi"), 8)


def test_verbatim_passage_is_flagged():
    sentence = "भारत की राजधानी नई दिल्ली है और यह एक बहुत बड़ा शहर है"
    rate, hits = overlap_rate([sentence], reference_from(sentence), shingle=8)
    assert rate == pytest.approx(1.0)
    assert hits == [0]


def test_disjoint_short_passage_is_not_flagged():
    rate, hits = overlap_rate(["आम", "नमस्ते"], reference_from("भारत की राजधानी नई दिल्ली है"), shingle=8)
    assert rate == pytest.approx(0.0)
    assert hits == []


def test_empty_text_is_not_counted_as_overlap():
    rate, hits = overlap_rate([""], reference_from("भारत की राजधानी नई दिल्ली है"), shingle=8)
    assert rate == pytest.approx(0.0)


def test_rate_is_over_all_texts_not_just_hits():
    sentence = "भारत की राजधानी नई दिल्ली है और यह एक बहुत बड़ा शहर है"
    rate, hits = overlap_rate([sentence, "आम"], reference_from(sentence), shingle=8)
    assert rate == pytest.approx(0.5)
    assert hits == [0]


def test_shingle_size_matters_for_a_short_text():
    """A 5-token passage cannot match an 8-token shingle but shares a 3-token one."""
    short = "भारत की राजधानी नई"
    reference = reference_from("भारत की राजधानी नई दिल्ली")
    assert overlap_rate([short], reference, shingle=8)[0] == pytest.approx(0.0)
    assert overlap_rate([short], token_shingles(tokenize("भारत की राजधानी नई दिल्ली", "hi"), 3), shingle=3)[0] == pytest.approx(1.0)
