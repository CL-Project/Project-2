"""Tests for the A4 vocabulary-layer classification.

The priority order is the whole point: Perso-Arabic before English before
Sanskritic, so a word with several etymological signals is labelled by the
layer that matters for Hindi.  The category fallback and the coverage
accounting are also checked.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a4_vocab_layers as a4  # noqa: E402


def test_perso_arabic_beats_sanskrit():
    text = "Borrowed from Persian, ultimately from Arabic; compare Sanskrit कल"
    assert a4.classify(text, []) == "Perso-Arabic"


def test_english_beats_sanskrit():
    assert a4.classify("Borrowed from English telephone; Sanskrit cognate", []) == "English"


def test_sanskritic_when_only_sanskrit():
    assert a4.classify("Inherited from Sanskrit किताब, through Prakrit", []) == "Sanskritic"


def test_other_loan_for_portuguese():
    assert a4.classify("Borrowed from Portuguese mesa", []) == "other loan"


def test_unknown_when_no_signal():
    assert a4.classify("", []) == "unknown"
    assert a4.classify("Etymology tree", []) == "unknown"


def test_category_fallback_only_when_text_is_empty():
    # No etymology text, but a Persian-derivation category: fallback applies.
    assert a4.classify("", ["Hindi terms derived from Persian"]) == "Perso-Arabic"
    # A Sanskrit category never overrides a Perso-Arabic etymology text.
    assert (
        a4.classify("Borrowed from Arabic", ["Hindi terms derived from Sanskrit"])
        == "Perso-Arabic"
    )


def test_category_names_reads_senses():
    entry = {
        "categories": [{"name": "Hindi lemmas"}],
        "senses": [{"categories": [{"name": "Hindi terms derived from English"}]}],
    }
    assert "Hindi terms derived from English" in a4.category_names(entry)


def test_load_layers_prefers_first_non_unknown(tmp_path):
    path = tmp_path / "kaikki.jsonl"
    import json

    rows = [
        {"word": "कल", "etymology_text": "Etymology tree", "senses": []},
        {"word": "कल", "etymology_text": "Inherited from Sanskrit कल्य", "senses": []},
        {"word": "आम", "etymology_text": "Borrowed from Persian", "senses": []},
        {"word": "other", "etymology_text": "Borrowed from English", "senses": []},
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    found = a4.load_layers({"कल", "आम"}, path)
    assert found["कल"]["layer"] == "Sanskritic"
    assert found["कल"]["n_entries"] == 2
    assert found["आम"]["layer"] == "Perso-Arabic"
    assert "other" not in found
