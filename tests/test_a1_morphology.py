"""Tests for the A1 morphology analysis.

Stanza is replaced by a tiny fake pipeline so the labelling logic, the feature
parsing and the bucket construction are tested without the model or any data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a1_morphology as a1  # noqa: E402


def test_parse_feats_handles_empty_and_multiple():
    assert a1.parse_feats("") == {}
    assert a1.parse_feats("Case=Nom|Number=Sing") == {"Case": "Nom", "Number": "Sing"}
    assert a1.parse_feats("Aspect=Perf|VerbForm=Part|Voice=Act")["VerbForm"] == "Part"


class _Word:
    def __init__(self, id_, text, upos, lemma, feats):
        self.id = id_
        self.text = text
        self.upos = upos
        self.lemma = lemma
        self.feats = feats


class _Sentence:
    def __init__(self, words):
        self.words = words


class _Document:
    def __init__(self, sentences):
        self.sentences = sentences


def _fake_nlp(tokens):
    """Return a document that mirrors ``tokens`` with a fixed lemma mapping."""
    lemmas = {"गया": "जाना", "किताबों": "किताब", "हिंदी": "हिंदी"}
    upos = {"गया": "VERB", "किताबों": "NOUN", "हिंदी": "PROPN"}
    words = [
        _Word(index + 1, token, upos.get(token, "NOUN"), lemmas.get(token, token), "Case=Nom")
        for index, token in enumerate(tokens)
    ]
    return _Document([_Sentence(words)])


def test_analyze_words_labels_inflection():
    context = {
        "गया": ("वह कल दिल्ली गया था और घर लौटा", 3),
        "किताबों": ("उसने किताबों को अलमारी में रखा और चला गया", 1),
        "हिंदी": ("हिंदी भारत की एक प्रमुख भाषा है और यह लोकप्रिय है", 0),
    }
    import src.textproc as textproc

    tokens = {word: textproc.tokenize(sentence, "hi") for word, (sentence, _) in context.items()}

    class FakePipeline:
        def __call__(self, tokens_in):
            return _fake_nlp(tokens_in[0])

    # The real find_context_sentences returns token positions; recompute them so
    # the fake pipeline receives exactly the tokens the analysis passes in.
    resolved = {}
    for word, (sentence, _) in context.items():
        resolved[word] = (sentence, tokens[word].index(word))

    labels = a1.analyze_words(resolved, nlp=FakePipeline())
    by_word = labels.set_index("word")
    assert bool(by_word.loc["गया", "inflected"]) is True  # गया -> जाना
    assert by_word.loc["गया", "upos"] == "VERB"
    assert bool(by_word.loc["किताबों", "inflected"]) is True  # किताबों -> किताब
    assert bool(by_word.loc["हिंदी", "inflected"]) is False  # lemma equals surface


def test_feature_buckets_adds_columns():
    frame = pd.DataFrame(
        [
            {"word": "a", "upos": "NOUN", "lemma": "a", "feats": "Case=Nom|Number=Sing", "inflected": True},
            {"word": "b", "upos": "PROPN", "lemma": "b", "feats": "", "inflected": False},
            {"word": "c", "upos": "VERB", "lemma": "d", "feats": "Aspect=Perf", "inflected": True},
        ]
    )
    result = a1.feature_buckets(frame)
    assert result["upos_bucket"].tolist() == ["NOUN", "other", "VERB"]
    assert result["has_Case"].tolist() == [True, False, False]
    assert result["has_Aspect"].tolist() == [False, False, True]


def test_per_bucket_flags_small_buckets():
    labels = pd.DataFrame(
        {
            "word": [f"w{index}" for index in range(40)],
            "upos_bucket": ["NOUN"] * 39 + ["ADJ"],
            "inflected": [True] * 40,
            "has_Case": [True] * 40,
            "has_Number": [True] * 40,
            "has_VerbForm": [False] * 40,
            "has_Aspect": [False] * 40,
        }
    )
    ranks = {
        "w2v": pd.Series([1] * 40, index=labels["word"]),
        "ft": pd.Series([2] * 40, index=labels["word"]),
    }
    table = a1.per_bucket_table(labels, ranks, n_boot=50, seed=1)
    adj = table[table["bucket"] == "upos:ADJ"]
    assert not adj.empty and bool(adj["small_bucket"].iloc[0])
    noun = table[table["bucket"] == "upos:NOUN"]
    assert not bool(noun["small_bucket"].iloc[0])
    # w2v ranks everything first, ft never, so P@1 is 1.0 and 0.0 respectively.
    assert noun[noun["system"] == "w2v"]["P@1"].iloc[0] == pytest.approx(1.0)
    assert noun[noun["system"] == "ft"]["P@1"].iloc[0] == pytest.approx(0.0)


def test_pairwise_inflected_only_uses_inflected_rows():
    labels = pd.DataFrame(
        {
            "word": ["w1", "w2", "w3"],
            "inflected": [True, True, False],
        }
    )
    ranks = {
        "w2v": pd.Series([2, 2, 1], index=["w1", "w2", "w3"]),
        "ft": pd.Series([1, 1, 2], index=["w1", "w2", "w3"]),
    }
    table = a1.pairwise_inflected(labels, ranks, n_boot=100, seed=1)
    assert table["n_items"].iloc[0] == 2
    # ft is right on both inflected words, w2v on neither: difference is exactly 1.
    assert table["mean_diff"].iloc[0] == pytest.approx(1.0)
