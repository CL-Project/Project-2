"""Offline tests for the demo's helper logic (D63).

Everything here runs on tiny synthetic data: no network, no GPU, no real
datasets.  The demo's ranking must behave like the evaluation code it mirrors,
and it must be unable to write an evaluation cache or a logged translation TSV.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import demo_core  # noqa: E402
from src import mt  # noqa: E402
from src.embeddings import encoders  # noqa: E402
from src.retrieval import rank_of_gold  # noqa: E402
from src.tasks import xquad  # noqa: E402


def make_question(qid: str, hi: str, paragraph_id: int) -> xquad.Question:
    """Build one XQuAD question for the resolution tests."""
    return xquad.Question(
        qid=qid, question_hi=hi, question_en=f"en {hi}", paragraph_id=paragraph_id
    )


def make_pool(n_candidates: int = 8) -> xquad.T3Pool:
    """Build a tiny T3 pool whose candidate ids are ``p-000`` … ``p-007``."""
    return xquad.T3Pool(
        setting="hi-en",
        query_lang="hi",
        doc_lang="en",
        query_ids=["q0", "q1"],
        query_texts=["सवाल एक", "सवाल दो"],
        candidate_ids=[f"p-{index:03d}" for index in range(n_candidates)],
        candidate_texts=[f"paragraph {index}" for index in range(n_candidates)],
        gold_indices=[[0], [1]],
    )


# --------------------------------------------------------------- ranking


def test_top_k_indices_orders_by_score_descending():
    scores = np.array([0.1, 0.9, 0.5, 0.7], dtype=np.float32)
    assert demo_core.top_k_indices(scores, k=3) == [1, 3, 2]


def test_top_k_indices_breaks_ties_on_the_lower_index():
    """Identical to ``src.retrieval.cosine_topk``'s deterministic tie-break."""
    scores = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    assert demo_core.top_k_indices(scores, k=2) == [0, 1]


def test_top_k_indices_is_clipped_to_the_pool_size():
    scores = np.array([0.2, 0.4], dtype=np.float32)
    assert demo_core.top_k_indices(scores, k=5) == [1, 0]


def test_gold_rank_matches_the_evaluation_helper():
    rng = np.random.default_rng(42)
    for _ in range(20):
        scores = rng.normal(size=64).astype(np.float32)
        gold = int(rng.integers(0, 64))
        assert demo_core.gold_rank(scores, gold) == rank_of_gold(scores, [gold])


def test_gold_rank_counts_strictly_higher_scores():
    scores = np.array([0.9, 0.8, 0.5, 0.4], dtype=np.float32)
    assert demo_core.gold_rank(scores, gold_index=2) == 3


def test_gold_rank_shares_the_rank_on_an_exact_tie():
    scores = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    assert demo_core.gold_rank(scores, gold_index=2) == 1


def test_top_k_and_gold_rank_reject_bad_input():
    with pytest.raises(ValueError):
        demo_core.top_k_indices(np.zeros((2, 2)), k=1)
    with pytest.raises(ValueError):
        demo_core.top_k_indices(np.zeros(3), k=0)


# ------------------------------------------------------- question resolution


def test_selected_question_with_empty_text_gets_its_gold():
    questions = {"q1": make_question("q1", "ग्रीक में टेनोफोरा?", 7)}
    query = demo_core.resolve_question("q1", "", questions)
    assert query.qid == "q1"
    assert query.text == "ग्रीक में टेनोफोरा?"
    assert query.gold_pid == "xq-007"
    assert query.has_gold


def test_unchanged_textbox_still_belongs_to_the_gold_question():
    questions = {"q1": make_question("q1", "ग्रीक में टेनोफोरा?", 7)}
    query = demo_core.resolve_question("q1", "  ग्रीक में टेनोफोरा?  ", questions)
    assert query.has_gold and query.gold_pid == "xq-007"


def test_edited_text_becomes_a_typed_question_without_gold():
    questions = {"q1": make_question("q1", "ग्रीक में टेनोफोरा?", 7)}
    query = demo_core.resolve_question("q1", "मेरा अपना सवाल", questions)
    assert query.qid is None
    assert query.gold_pid is None
    assert not query.has_gold
    assert query.text == "मेरा अपना सवाल"


def test_no_selection_and_no_text_is_empty():
    query = demo_core.resolve_question(None, "   ", {})
    assert query.text == "" and not query.has_gold


def test_typed_question_without_a_selection_has_no_gold():
    query = demo_core.resolve_question(None, "कुछ सवाल", {})
    assert query.text == "कुछ सवाल" and query.gold_pid is None


def test_gold_pid_padding_matches_the_pool_contract():
    assert demo_core.gold_pid_of(make_question("q", "x", 7)) == "xq-007"
    assert demo_core.gold_pid_of(make_question("q", "x", 123)) == "xq-123"


# ------------------------------------------------------- translation caches


def test_demo_mt_cache_path_is_never_an_evaluation_cache():
    """A live translation must not be able to overwrite a logged TSV (D63)."""
    evaluation = {
        mt.DEFAULT_CACHE_NAMES[0],
        mt.DEFAULT_CACHE_NAMES[1],
        "t3_tt_en.tsv",
        "t3_tt_en.nllb600m.tsv",
        "xquad_hi2en.nllb600m.tsv",
    }
    for model in (None, "opus", "nllb600m"):
        path = demo_core.demo_mt_cache_path(model)
        assert path.name not in evaluation
        assert path.parent == demo_core.MT_DEMO_DIR
        assert "demo" in path.name


def test_demo_mt_cache_path_does_not_trip_the_mt_guard():
    """``mt.translate_cached`` refuses a named model on the baseline cache."""
    path = demo_core.demo_mt_cache_path("nllb600m")
    assert path.name not in mt.DEFAULT_CACHE_NAMES
    assert path != demo_core.demo_mt_cache_path(None)


def test_different_models_get_different_demo_caches():
    assert demo_core.demo_mt_cache_path("nllb600m") != demo_core.demo_mt_cache_path(None)
    assert demo_core.demo_mt_cache_path("opus") == demo_core.demo_mt_cache_path(None)


def test_logged_translation_is_read_without_touching_the_file(tmp_path):
    path = tmp_path / "logged.tsv"
    path.write_text("source\ttranslation\nसवाल\tquestion\n", encoding="utf-8")
    before = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)

    cached = demo_core.read_translation_cache(path)

    after = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    assert cached == {"सवाल": "question"}
    assert after == before


def test_read_translation_cache_rejects_a_wrong_header(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("a\tb\nx\ty\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        demo_core.read_translation_cache(path)


# --------------------------------------------------------------- taxonomy


def write_taxonomy_csv(path: Path, rows: list[dict]) -> None:
    """Write a taxonomy CSV with the S43 column order."""
    pd.DataFrame(rows, columns=list(demo_core.TAXONOMY_COLUMNS)).to_csv(path, index=False)


def taxonomy_row(item_id: str, *, system: str = "w2v", label: str = "other", **extra) -> dict:
    """Return one taxonomy row with sensible defaults."""
    row = {
        "item_id": item_id,
        "task": "t3_xquad",
        "system": system,
        "query_hi": f"सवाल {item_id}",
        "gold_en": "gold text",
        "retrieved_en": "retrieved text",
        "gold_rank": 3,
        "primary_label": label,
        "secondary_label": "",
        "notes": "",
        "annotator": "AI (Command Code)",
    }
    row.update(extra)
    return row


def test_load_taxonomy_merges_duplicates_and_keeps_the_first_nonempty_field(tmp_path):
    write_taxonomy_csv(
        tmp_path / "failures_w2v__t3_xquad.csv",
        [taxonomy_row("a", secondary_label="", notes="")],
    )
    write_taxonomy_csv(
        tmp_path / "labelling_worklist.csv",
        [taxonomy_row("a", secondary_label="numbers, dates or units", notes="from the worklist")],
    )
    table = demo_core.load_taxonomy(
        tmp_path,
        sources=("failures_w2v__t3_xquad.csv", "labelling_worklist.csv"),
    )
    assert len(table.frame) == 1
    assert table.n_duplicates == 1
    assert table.frame.iloc[0]["secondary_label"] == "numbers, dates or units"
    assert "failures_w2v__t3_xquad.csv" in table.frame.iloc[0]["source_file"]
    assert "labelling_worklist.csv" in table.frame.iloc[0]["source_file"]


def test_load_taxonomy_drops_unlabelled_rows_instead_of_inventing_a_label(tmp_path):
    write_taxonomy_csv(
        tmp_path / "failure.csv",
        [taxonomy_row("labelled", label="other"), taxonomy_row("empty", label="")],
    )
    table = demo_core.load_taxonomy(tmp_path, sources=("failure.csv",))
    assert len(table.frame) == 1
    assert table.n_unlabelled == 1
    assert table.frame.iloc[0]["item_id"] == "labelled"


def test_load_taxonomy_reports_missing_files(tmp_path):
    write_taxonomy_csv(tmp_path / "present.csv", [taxonomy_row("a")])
    table = demo_core.load_taxonomy(tmp_path, sources=("present.csv", "absent.csv"))
    assert table.missing_files == [str(tmp_path / "absent.csv")]
    assert len(table.frame) == 1


def test_load_taxonomy_with_nothing_found_is_empty_not_invented(tmp_path):
    table = demo_core.load_taxonomy(tmp_path, sources=("absent.csv",))
    assert table.frame.empty
    assert "No labelled taxonomy rows" in demo_core.taxonomy_summary(table)


def test_load_taxonomy_rejects_a_file_without_the_schema(tmp_path):
    (tmp_path / "bad.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        demo_core.load_taxonomy(tmp_path, sources=("bad.csv",))


def test_filter_taxonomy_applies_each_filter_and_all_disables_it(tmp_path):
    write_taxonomy_csv(
        tmp_path / "f.csv",
        [
            taxonomy_row("a", system="w2v", label="other"),
            taxonomy_row("b", system="labse", label="truncation"),
            taxonomy_row("c", system="labse", label="other"),
        ],
    )
    frame = demo_core.load_taxonomy(tmp_path, sources=("f.csv",)).frame
    assert len(demo_core.filter_taxonomy(frame)) == 3
    assert len(demo_core.filter_taxonomy(frame, system="labse")) == 2
    assert len(demo_core.filter_taxonomy(frame, system="labse", label="other")) == 1
    assert len(demo_core.filter_taxonomy(frame, task="t2_flores")) == 0


def test_taxonomy_table_frame_truncates_long_text(tmp_path):
    long_text = "x" * 500
    write_taxonomy_csv(tmp_path / "f.csv", [taxonomy_row("a", query_hi=long_text)])
    frame = demo_core.load_taxonomy(tmp_path, sources=("f.csv",)).frame
    shown = demo_core.taxonomy_table_frame(frame, text_limit=40)
    assert len(shown.iloc[0]["query_hi"]) <= 40
    assert "gold_en" not in shown.columns


def test_taxonomy_detail_html_escapes_markup(tmp_path):
    write_taxonomy_csv(tmp_path / "f.csv", [taxonomy_row("a", notes="<script>x</script>")])
    frame = demo_core.load_taxonomy(tmp_path, sources=("f.csv",)).frame
    html = demo_core.taxonomy_detail_html(frame, "a")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_taxonomy_choices_are_sorted_with_all_first(tmp_path):
    write_taxonomy_csv(
        tmp_path / "f.csv",
        [taxonomy_row("a", system="w2v"), taxonomy_row("b", system="labse")],
    )
    choices = demo_core.taxonomy_choices(demo_core.load_taxonomy(tmp_path, sources=("f.csv",)))
    assert choices["system"] == ["all", "labse", "w2v"]


# ----------------------------------------------------------- device override


def test_device_override_defaults_to_none_and_restores():
    original = encoders.device_override()
    try:
        encoders.set_device_override(None)
        assert encoders.device_override() is None
        encoders.set_device_override("cpu")
        assert encoders.device_override() == "cpu"
        assert encoders._device() == "cpu"
        encoders.set_device_override(None)
        assert encoders.device_override() is None
    finally:
        encoders.set_device_override(original)


def test_device_override_rejects_an_unknown_device():
    with pytest.raises(ValueError):
        encoders.set_device_override("tpu")


def test_encoder_built_under_the_override_targets_cpu():
    original = encoders.device_override()
    try:
        encoders.set_device_override("cpu")
        settings = encoders.encoder_settings("labse")
        encoder = encoders._Encoder(settings)
        try:
            assert encoder.device == "cpu"
        finally:
            encoder.free()
    finally:
        encoders.set_device_override(original)


# --------------------------------------------------------------- rendering


def test_render_system_escapes_the_paragraph_text():
    pool = make_pool()
    result = demo_core.SystemResult(
        system="w2v", top=[("p-000", 0.9)], gold_rank=1, gold_pid="p-000"
    )
    pool_texts = list(pool.candidate_texts)
    pool_texts[0] = "<b>bold</b> paragraph"
    pool = xquad.T3Pool(**{**pool.__dict__, "candidate_texts": pool_texts})
    html = demo_core.render_system(result, pool)
    assert "<b>bold</b> paragraph" not in html
    assert "&lt;b&gt;bold&lt;/b&gt; paragraph" in html


def test_render_system_highlights_the_gold_and_shows_its_rank():
    pool = make_pool()
    result = demo_core.SystemResult(
        system="ft",
        top=[("p-000", 0.9), ("p-001", 0.8)],
        gold_rank=2,
        gold_pid="p-001",
    )
    html = demo_core.render_system(result, pool)
    assert "gold rank 2" in html
    assert html.count("demo-gold'") == 1


def test_render_system_shows_a_message_instead_of_a_ranking():
    result = demo_core.SystemResult(system="w2v", message="No in-vocabulary words")
    html = demo_core.render_system(result, make_pool())
    assert "No in-vocabulary words" in html
    assert "demo-list" not in html


def test_render_system_flags_an_all_oov_message_without_a_gold_tag():
    result = demo_core.SystemResult(
        system="w2v", message="No in-vocabulary words: the SIF vector is empty (2 tokens)."
    )
    html = demo_core.render_system(result, make_pool())
    assert "gold rank" not in html


def test_render_translations_marks_the_toggle_as_post_hoc():
    response = demo_core.DemoResponse(
        query=demo_core.Query(text="सवाल"),
        translate=True,
        results={},
        translations={"dense": ("a question", "logged run (t3_tt_en.nllb600m.tsv)")},
    )
    html = demo_core.render_translations(response)
    assert "POST-HOC" in html
    assert "a question" in html


def test_render_translations_is_empty_for_an_empty_query():
    response = demo_core.DemoResponse(
        query=demo_core.Query(text=""), translate=False, results={}
    )
    assert demo_core.render_translations(response) == ""


def test_truncate_never_exceeds_the_limit():
    assert len(demo_core.truncate("abcdef", 4)) <= 4
    assert demo_core.truncate(None, 4) == ""
    assert demo_core.truncate("ab", 10) == "ab"


# ------------------------------------------------------------- app wiring


def test_app_builds_with_a_stub_demo_and_the_real_taxonomy(tmp_path):
    """The Gradio wiring must build offline, without loading a model.

    A tuple returned for a single output broke ``gr.Dataframe`` at runtime once,
    so the component graph is pinned here.
    """
    gradio = pytest.importorskip("gradio")
    from app import demo as demo_ui

    write_taxonomy_csv(
        tmp_path / "f.csv",
        [taxonomy_row("a", system="w2v"), taxonomy_row("b", system="labse")],
    )
    taxonomy = demo_core.load_taxonomy(tmp_path, sources=("f.csv",))

    question = make_question("q1", "सवाल एक", 0)
    stub_pool = make_pool()

    class StubDemo:
        data = type("D", (), {"questions": [question]})()
        questions_by_qid = {"q1": question}
        pool = stub_pool
        mappings = {}
        cpu_pinned = set()
        paragraph_vectors = {}

        def search(self, query, *, translate):
            return demo_core.DemoResponse(query=query, translate=translate, results={})

    app = demo_ui.build_demo(StubDemo(), taxonomy)
    assert isinstance(app, gradio.Blocks)
    assert any(
        isinstance(block, gradio.Dataframe) for block in app.blocks.values()
    )

    handlers = {dep.fn.__name__: dep.fn for dep in app.fns.values()}
    detail = handlers["show_detail"]
    event = gradio.SelectData(target=None, data={"index": [0, 0], "selected": True, "value": None})
    assert "item id" in detail("all", "all", "all", event)
    out_of_range = gradio.SelectData(
        target=None, data={"index": [999, 0], "selected": True, "value": None}
    )
    assert "Select a row" in detail("all", "all", "all", out_of_range)
    assert "Select a row" in detail("all", "all", "all", None)


def test_dropdown_change_replaces_a_stale_textbox_and_scores_the_new_question(tmp_path):
    """Regression: changing the dropdown used to rescore the previous text.

    The old text no longer equals the new question, so ``resolve_question``
    treated it as a typed query and the tab kept showing the previous results.
    """
    gradio = pytest.importorskip("gradio")
    from app import demo as demo_ui

    write_taxonomy_csv(tmp_path / "f.csv", [taxonomy_row("a")])
    taxonomy = demo_core.load_taxonomy(tmp_path, sources=("f.csv",))

    first = make_question("q1", "पहला सवाल", 0)
    second = make_question("q2", "दूसरा सवाल", 1)
    scored: list[str] = []

    class StubDemo:
        data = type("D", (), {"questions": [first, second]})()
        questions_by_qid = {"q1": first, "q2": second}
        pool = make_pool()
        mappings = {}
        cpu_pinned = set()
        paragraph_vectors = {}

        def search(self, query, *, translate):
            scored.append(query.text)
            return demo_core.DemoResponse(query=query, translate=translate, results={})

    app = demo_ui.build_demo(StubDemo(), taxonomy)
    handlers = {dep.fn.__name__: dep.fn for dep in app.fns.values()}
    outputs = handlers["run_selected"]("q2", first.question_hi, False)

    assert outputs[0] == second.question_hi, "the textbox must be replaced"
    assert scored == [second.question_hi], "the new question must be the one scored"
