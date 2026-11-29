"""Tests for X2.2 translate-test pool handling.

The critical property is that translate-test must change **only** the query
strings, and must make the pool look monolingual so every downstream path skips
Procrustes by itself.  A regex or a bespoke branch in the static path would be
the easy wrong fix; this pins the invariant instead.
"""

import pytest

from src.tasks.xquad import PoolParagraph, T3Pool, build_pool, with_queries


class _Question:
    def __init__(self, qid, hi, en, paragraph_id):
        self.qid = qid
        self.question_hi = hi
        self.question_en = en
        self.paragraph_id = paragraph_id


class _Data:
    def __init__(self, questions, n_paragraphs):
        self.questions = questions
        self.n_paragraphs = n_paragraphs


def make_pool():
    pools = {
        "en": [
            PoolParagraph(p["pid"], p["text"], p["gold"]) for p in (
                {"pid": "xq-000", "text": "alpha paragraph", "gold": True},
                {"pid": "xq-001", "text": "beta paragraph", "gold": True},
                {"pid": "d-00", "text": "distractor", "gold": False},
            )
        ],
        "hi": [
            PoolParagraph(p["pid"], p["text"], p["gold"]) for p in (
                {"pid": "xq-000", "text": "अल्फा", "gold": True},
                {"pid": "xq-001", "text": "बीटा", "gold": True},
                {"pid": "d-00", "text": "असंबद्ध", "gold": False},
            )
        ],
    }
    data = _Data(
        [_Question("q1", "प्रश्न एक", "question one", 0), _Question("q2", "प्रश्न दो", "question two", 1)],
        n_paragraphs=2,
    )
    return build_pool(data, setting="hi-en", pools=pools)


def test_translate_test_changes_only_the_query_side():
    pool = make_pool()
    translated = with_queries(pool, ["q one", "q two"], "en")

    assert translated.query_texts == ["q one", "q two"]
    assert translated.query_ids == pool.query_ids
    assert translated.candidate_texts == pool.candidate_texts
    assert translated.candidate_ids == pool.candidate_ids
    assert translated.gold_indices == pool.gold_indices
    assert translated.n_candidates == pool.n_candidates


def test_translate_test_makes_the_pool_look_monolingual():
    """This is what makes Procrustes get skipped without a special case."""
    pool = make_pool()
    assert pool.query_lang != pool.doc_lang
    translated = with_queries(pool, ["a", "b"], "en")
    assert translated.query_lang == translated.doc_lang == "en"


def test_wrong_query_count_is_rejected():
    with pytest.raises(ValueError, match="query texts for"):
        with_queries(make_pool(), ["only one"], "en")


def test_original_pool_is_not_mutated():
    pool = make_pool()
    original = list(pool.query_texts)
    with_queries(pool, ["x", "y"], "en")
    assert list(pool.query_texts) == original
    assert pool.query_lang == "hi"


def test_setting_is_preserved_for_filenames():
    """The tag carries the fact of translate-test; the pool keeps its setting."""
    translated = with_queries(make_pool(), ["a", "b"], "en")
    assert translated.setting == "hi-en"


# --- CLI guards --------------------------------------------------------------


def test_translate_test_flag_parses():
    from scripts.run_eval import parse_args

    args = parse_args(["--task", "t3_xquad", "--system", "me5", "--translate-test"])
    assert args.translate_test is True


def test_flag_defaults_to_off():
    from scripts.run_eval import parse_args

    args = parse_args(["--task", "t3_xquad", "--system", "me5"])
    assert args.translate_test is False
