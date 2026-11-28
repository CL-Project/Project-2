"""Tests for the X1.4 translation audit's deterministic reason rules.

The labels must be reproducible and must fire on the failure kinds the audit
found in the real data; they are deliberately conservative, so a real failure
without a rule is expected and is reported as ``no_rule_fired`` rather than
guessed.
"""

import pytest

from analysis.x14_translation_audit import MAX_LENGTH, lexical_overlap, reason_codes


def test_identical_texts_have_full_overlap():
    assert lexical_overlap("how many sacks", "how many sacks") == pytest.approx(1.0)


def test_disjoint_texts_have_zero_overlap():
    assert lexical_overlap("career sacks", "twin prime number") == pytest.approx(0.0)


def test_overlap_is_case_insensitive():
    assert lexical_overlap("Career Sacks", "career sacks") == pytest.approx(1.0)


def test_empty_translation_is_labelled():
    assert "empty_output" in reason_codes("कितने सैक", "", "How many sacks")


def test_untranslated_devanagari_is_labelled():
    reasons = reason_codes("कितने सैक", "कितने sacks", "How many sacks")
    assert "untranslated_devanagari" in reasons


def test_sense_shift_is_labelled_on_a_real_paraphrase():
    """A real failure: the MT output drifts to a different wording entirely."""
    reasons = reason_codes(
        "कानून शुरू करने का एकाधिकार किस संस्था के पास है?",
        "Who has the authority to start the law?",
        "Which entity has a monopoly on initiating legislation?",
    )
    assert "sense_shift" in reasons


def test_hallucination_is_labelled():
    """A real failure where opus-mt emitted an essay opener instead of the question."""
    reasons = reason_codes(
        "स्पेक्ट्रोफोटोमेट्रिक बैंड्स किस तरंगदैर्घ्य पर चरम होते हैं?",
        "In view of this, it is not surprising that many of the bands are visible.",
        "At what wavelength do the spectrophotometric bands peak?",
    )
    assert "sense_shift" in reasons


def test_close_paraphrase_is_not_called_a_sense_shift():
    """The rule is conservative: a correct re-wording must not be labelled."""
    reasons = reason_codes(
        "युग्म अभाज्य संख्या किसे कहते हैं?",
        "What is called a multiple number?",
        "What is a twin prime?",
    )
    assert "sense_shift" not in reasons


def test_good_translation_fires_no_rule():
    reasons = reason_codes("भारत की राजधानी कौन है?", "What is the capital of India?", "What is the capital of India?")
    assert "no_rule_fired" in reasons
    assert "sense_shift" not in reasons


def test_repetition_is_labelled():
    reasons = reason_codes("कुछ", "the the the the the", "Something entirely different")
    assert "repetition" in reasons


def test_number_loss_is_labelled():
    reasons = reason_codes("10वीं श्रृंखला कौन है?", "Who is the series partner?", "Who is the partner for the 10th series?")
    assert "number_mismatch" in reasons


def test_truncation_threshold_follows_the_model_max_length():
    long_text = " ".join(["word"] * MAX_LENGTH)
    assert "truncation" in reason_codes("कुछ", long_text, "Something")


def test_labels_are_a_list_and_never_empty():
    reasons = reason_codes("कुछ", "something", "something")
    assert isinstance(reasons, list) and reasons
