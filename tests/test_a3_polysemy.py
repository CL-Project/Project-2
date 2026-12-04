"""Tests for the A3 polysemy probe.

No model is loaded: the probe validation and the per-item scoring arithmetic are
exercised on synthetic vectors, and the draft template is checked to be
well-formed and never auto-verified.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from analysis import a3_polysemy as a3  # noqa: E402


def _write_probe(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows, columns=list(a3.COLUMNS))
    frame.to_csv(path, sep="\t", index=False)


GOOD_ROW = {
    "id": "1",
    "word": "कल",
    "word_romanized": "kal",
    "intended_sense": "yesterday",
    "hindi_sentence": "मैं कल दिल्ली गया था।",
    "english_match": "I went to Delhi yesterday.",
    "english_contrast": "I will go to Delhi tomorrow.",
    "status": "verified",
    "annotator": "human",
}


def test_load_probe_accepts_a_valid_row(tmp_path):
    path = tmp_path / "probe.tsv"
    _write_probe(path, [GOOD_ROW])
    frame = a3.load_probe(path)
    assert len(frame) == 1
    assert frame.iloc[0]["status"] == "verified"


def test_load_probe_rejects_missing_word_in_sentence(tmp_path):
    path = tmp_path / "probe.tsv"
    row = dict(GOOD_ROW, hindi_sentence="मैं दिल्ली गया था।")
    _write_probe(path, [row])
    with pytest.raises(SystemExit, match="does not occur"):
        a3.load_probe(path)


def test_load_probe_rejects_bad_status(tmp_path):
    path = tmp_path / "probe.tsv"
    _write_probe(path, [dict(GOOD_ROW, status="approved")])
    with pytest.raises(SystemExit, match="status"):
        a3.load_probe(path)


def test_load_probe_rejects_identical_match_and_contrast(tmp_path):
    path = tmp_path / "probe.tsv"
    _write_probe(path, [dict(GOOD_ROW, english_contrast=GOOD_ROW["english_match"])])
    with pytest.raises(SystemExit, match="identical"):
        a3.load_probe(path)


def test_score_probe_marks_pass_and_fail():
    frame = pd.DataFrame([GOOD_ROW])
    # Fake helper: return unit vectors where the match is closer than contrast.
    n = len(frame)

    def fake_system_vectors(system, hi_texts, en_texts, *, helper):
        hi = np.array([[1.0, 0.0]], dtype=np.float32)
        en = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)  # match, contrast
        return hi, en

    import analysis.a3_polysemy as module

    original = module.system_vectors
    module.system_vectors = fake_system_vectors
    try:
        scored = a3.score_probe(frame, helper=object(), systems=["w2v"])
    finally:
        module.system_vectors = original
    assert len(scored) == 1
    row = scored.iloc[0]
    assert bool(row["passed"]) is True
    assert row["margin"] > 0

    # Swap the two English vectors: the contrast is now closer, so it must fail.
    def fake_flipped(system, hi_texts, en_texts, *, helper):
        hi = np.array([[1.0, 0.0]], dtype=np.float32)
        en = np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float32)
        return hi, en

    module.system_vectors = fake_flipped
    try:
        scored = a3.score_probe(frame, helper=object(), systems=["w2v"])
    finally:
        module.system_vectors = original
    assert bool(scored.iloc[0]["passed"]) is False


def test_draft_template_is_valid_and_unverified(tmp_path):
    path = tmp_path / "probe.tsv"
    a3.write_draft_template(path)
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert list(frame.columns) == list(a3.COLUMNS)
    assert (frame["status"] == "draft").all()
    # Every draft must still pass structural validation.
    loaded = a3.load_probe(path)
    assert (loaded["status"] == "draft").all()


def test_summary_table_counts_passes():
    scored = pd.DataFrame(
        {
            "system": ["w2v", "w2v", "labse", "labse"],
            "margin": [0.2, -0.1, 0.3, 0.4],
            "passed": [True, False, True, True],
        }
    )
    summary = a3.summary_table(scored).set_index("system")
    assert summary.loc["w2v", "n_passed"] == 1
    assert summary.loc["labse", "pass_rate"] == pytest.approx(1.0)
