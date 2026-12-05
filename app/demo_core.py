"""Core logic for the local T3 hi-en demo (D63).

This module holds everything that can be wrong about the demo — the pool, the
paragraph matrices, the per-query ranking and the translation lookup — and
imports no UI library.  ``app/demo.py`` only wires Gradio widgets to it, so the
parity check (``analysis/check_demo_parity.py``) and the offline tests exercise
exactly the code the browser runs.

Everything here is **read-only** with respect to the evaluation artefacts
(AGENTS.md §12, D63):

* paragraph vectors are loaded through :func:`encoders.encode` with
  ``cache=False`` (read the existing cache, never write) and through
  :func:`scripts.run_eval.t3_paragraph_matrix`, whose cached SIF principal
  components are checked for existence first so a missing file raises instead of
  being created;
* a live query never passes ``dataset``/``lang`` to :func:`encoders.encode`, so
  no cache path is even constructed for it;
* translations for XQuAD questions are read from the TSVs the logged runs used;
  translations for typed questions go to ``data/vectors/demo/mt/``, whose file
  names are distinct from every evaluation cache.

The systems are scored exactly as ``run_eval.py --task t3_xquad`` scores them:
SIF paragraph vectors for ``w2v``/``ft`` (Hindi mapped into the English space
with the direction's Procrustes map), encoder ``query``/``passage`` vectors for
LaBSE/mE5, and BM25 with ``k1=1.5, b=0.75`` over a machine translation for
``bm25_mt``.  The "translate query first" toggle reproduces the X2.2
translate-test path (D63 labels it post-hoc).
"""

from __future__ import annotations

import html
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_eval import direction_mapping, t3_paragraph_matrix  # noqa: E402
from src.embeddings import encoders  # noqa: E402
from src.rankers import BM25Corpus, bm25_settings, bm25_stopwords  # noqa: E402
from src.retrieval import rank_of_gold  # noqa: E402
from src.tasks import xquad  # noqa: E402
from src.textproc import tokenize  # noqa: E402

LOGGER = logging.getLogger("demo")

SETTING = "hi-en"
QUERY_LANG, DOC_LANG = "hi", "en"
ENCODER_SYSTEMS = ("labse", "me5")
STATIC_SYSTEMS = ("w2v", "ft")
DENSE_SYSTEMS = STATIC_SYSTEMS + ENCODER_SYSTEMS
SYSTEMS = ("bm25_mt",) + DENSE_SYSTEMS
TOP_K = 5

DATA_DIR = REPO_ROOT / "data"
RAW_XQUAD = DATA_DIR / "raw" / "xquad"
PROCESSED = DATA_DIR / "processed"
VECTORS = DATA_DIR / "vectors"
SIF_PC_DIR = VECTORS / "sif_pc"
MUSE_DIR = DATA_DIR / "raw" / "muse"
MT_DEMO_DIR = VECTORS / "demo" / "mt"

TAXONOMY_DIR = REPO_ROOT / "analysis" / "taxonomy"
TAXONOMY_SOURCES = (
    "failures_w2v__t2_flores.csv",
    "failures_w2v__t3_xquad.csv",
    "failures_labse__t3_xquad.csv",
    "labelling_worklist.csv",
)
TAXONOMY_COLUMNS = (
    "item_id",
    "task",
    "system",
    "query_hi",
    "gold_en",
    "retrieved_en",
    "gold_rank",
    "primary_label",
    "secondary_label",
    "notes",
    "annotator",
)

# The TSVs the logged runs actually used.  Dense translate-test rows read
# t3_tt_en.nllb600m.tsv (X2.2); bm25_mt reads its own per-model cache, opus for
# the frozen row and NLLB for the bm25_mt-nllb row (X2.1).
DENSE_TT_CACHE = PROCESSED / "t3_tt_en.nllb600m.tsv"
BM25_OPUS_CACHE = PROCESSED / "xquad_hi2en.tsv"
BM25_NLLB_CACHE = PROCESSED / "xquad_hi2en.nllb600m.tsv"

STATIC = SimpleNamespace(mapping_dir=None, static_root=None)


@dataclass(frozen=True)
class Query:
    """A resolved question: the text to score, and the gold paragraph when known."""

    text: str
    qid: str | None = None
    gold_pid: str | None = None

    @property
    def has_gold(self) -> bool:
        """Return whether this question has a gold paragraph."""
        return self.gold_pid is not None


@dataclass
class SystemResult:
    """One system's answer for one question."""

    system: str
    top: list[tuple[str, float]] = field(default_factory=list)
    gold_rank: int | None = None
    gold_pid: str | None = None
    used_text: str = ""
    translation: str | None = None
    note: str = ""
    message: str = ""
    scores: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        """Return whether the system produced a ranking."""
        return not self.message

    def orderly(self, gold_index: int | None) -> bool:
        """Return whether a full score vector exists for ``gold_index``."""
        return self.ok and self.scores is not None and gold_index is not None


@dataclass
class DemoResponse:
    """Every system's answer plus the translations and warnings of one request."""

    query: Query
    translate: bool
    results: dict[str, SystemResult]
    translations: dict[str, tuple[str, str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class TaxonomyTable:
    """The merged labelled failure table and how it was assembled."""

    frame: pd.DataFrame
    missing_files: list[str]
    n_rows_per_file: dict[str, int]
    n_unlabelled: int
    n_duplicates: int


def gold_pid_of(question: xquad.Question) -> str:
    """Return the pool pid of a question's gold paragraph."""
    return f"{xquad.GOLD_PID_PREFIX}{question.paragraph_id:03d}"


def resolve_question(
    selected_qid: str | None,
    text: str,
    questions_by_qid: dict[str, xquad.Question],
) -> Query:
    """Resolve the dropdown and the textbox into one question.

    Gold exists **only** when the scored text is a dataset question: either the
    textbox is empty and a question is selected, or the textbox still holds that
    question's exact Hindi text.  Any other text is a typed question and has no
    gold, which is what keeps a typed query from ever being scored against a
    gold it does not have.
    """
    raw = (text or "").strip()
    question = questions_by_qid.get(selected_qid or "")

    if not raw:
        if question is None:
            return Query(text="")
        return Query(text=question.question_hi, qid=question.qid, gold_pid=gold_pid_of(question))
    if question is not None and raw == question.question_hi.strip():
        return Query(text=raw, qid=question.qid, gold_pid=gold_pid_of(question))
    return Query(text=raw)


def top_k_indices(scores: np.ndarray, k: int = TOP_K) -> list[int]:
    """Return the indices of the ``k`` highest scores, best first.

    Ties break on the smaller candidate index, matching
    :func:`src.retrieval.cosine_topk`.
    """
    values = np.asarray(scores, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("scores must be a 1-D array")
    if k < 1:
        raise ValueError("k must be >= 1")
    return [int(index) for index in np.argsort(-values, kind="stable")[: min(k, values.size)]]


def gold_rank(scores: np.ndarray, gold_index: int) -> int:
    """Return the 1-based rank of the gold candidate (ties share a rank)."""
    return int(rank_of_gold(np.asarray(scores, dtype=np.float32), [gold_index]))


def demo_mt_cache_path(model: str | None) -> Path:
    """Return the demo-only translation cache for ``model``.

    The file name is deliberately different from every evaluation cache, so a
    live translation can never be written into ``xquad_hi2en.tsv`` or
    ``t3_tt_en.*.tsv``.
    """
    from src import mt as mt_module

    return mt_module.variant_cache_path(MT_DEMO_DIR / "xquad_demo_hi2en.tsv", model)


def read_translation_cache(path: Path | str) -> dict[str, str]:
    """Read a two-column translation TSV without ever writing it."""
    from src import mt as mt_module

    return mt_module._read_cache(Path(path))


def truncate(text: Any, limit: int = 240) -> str:
    """Return ``text`` shortened to ``limit`` characters with an ellipsis."""
    value = "" if text is None else str(text)
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _sif_pc_path(system: str, lang: str, mapped: bool) -> Path:
    """Return the paragraph SIF principal-component path T3 reads."""
    tag = "mapped" if mapped else "plain"
    return SIF_PC_DIR / f"{system}__{lang}__paragraph__{tag}.npy"


class RetrievalDemo:
    """The T3 hi-en pool plus one precomputed paragraph matrix per system.

    Construct with :meth:`load`; the expensive work (reading the pool, reading
    the cached paragraph vectors, tokenizing the BM25 corpus) happens once.  A
    request then encodes only its query.
    """

    def __init__(
        self,
        *,
        data: xquad.XQuadData,
        pool: xquad.T3Pool,
        paragraph_vectors: dict[str, np.ndarray],
        bm25: BM25Corpus | None,
        bm25_params: dict[str, float],
        mappings: dict[str, Any],
        load_notes: list[str],
    ) -> None:
        self.data = data
        self.pool = pool
        self.paragraph_vectors = paragraph_vectors
        self.bm25 = bm25
        self.bm25_params = bm25_params
        self.mappings = mappings
        self.load_notes = load_notes
        self.questions_by_qid = {question.qid: question for question in data.questions}
        self.position_of_qid = {qid: index for index, qid in enumerate(pool.query_ids)}
        self.position_of_pid = {pid: index for index, pid in enumerate(pool.candidate_ids)}
        self.cpu_pinned: set[str] = set()
        self._logged: dict[Path, dict[str, str]] = {}

    # ------------------------------------------------------------------ setup

    @classmethod
    def load(
        cls,
        *,
        systems: Sequence[str] = SYSTEMS,
        device: str = "auto",
    ) -> "RetrievalDemo":
        """Load the pool, the paragraph matrices and the BM25 corpus.

        Args:
            systems: subset of :data:`SYSTEMS` to make ready.  Only the
                requested systems pay their startup cost.
            device: ``"cpu"`` pins encoder inference to the CPU before any model
                is loaded; ``"auto"`` leaves the normal CUDA choice.

        Raises:
            FileNotFoundError: when a required input or cached artefact is
                missing.  Nothing is created: a missing SIF principal component
                would otherwise be fitted and written by
                ``t3_paragraph_matrix``.
        """
        unknown = [system for system in systems if system not in SYSTEMS]
        if unknown:
            raise ValueError(f"unknown demo systems {unknown}; expected a subset of {SYSTEMS}")
        if device not in {"auto", "cpu"}:
            raise ValueError(f"device must be 'auto' or 'cpu', got {device!r}")
        if device == "cpu":
            encoders.set_device_override("cpu")

        notes: list[str] = []
        started = time.perf_counter()
        data = xquad.load_xquad(
            RAW_XQUAD,
            expected_questions=1190,
            expected_paragraphs=240,
        )
        pools = xquad.load_pools(PROCESSED)
        pool = xquad.build_pool(data, setting=SETTING, pools=pools)
        notes.append(
            f"pool: {pool.n_queries} questions x {pool.n_candidates} paragraphs "
            f"({time.perf_counter() - started:.2f} s)"
        )

        paragraph_vectors: dict[str, np.ndarray] = {}
        for system in systems:
            if system not in DENSE_SYSTEMS:
                continue
            matrix, message = cls._load_paragraphs(system, pool)
            paragraph_vectors[system] = matrix
            notes.append(message)

        bm25 = None
        bm25_params: dict[str, float] = {}
        if "bm25_mt" in systems:
            started = time.perf_counter()
            bm25 = BM25Corpus.build(pool.candidate_texts, lang=DOC_LANG, stopwords=bm25_stopwords())
            bm25_params = bm25_settings()
            notes.append(
                f"bm25_mt: index over {pool.n_candidates} paragraphs, "
                f"k1={bm25_params['k1']} b={bm25_params['b']} "
                f"({time.perf_counter() - started:.2f} s)"
            )

        mappings: dict[str, Any] = {}
        for system in systems:
            if system not in STATIC_SYSTEMS:
                continue
            started = time.perf_counter()
            mapping, n_used = direction_mapping(STATIC, system, SETTING, QUERY_LANG, DOC_LANG)
            mappings[system] = mapping
            notes.append(
                f"{system}: hi->en Procrustes on {n_used} MUSE train pairs "
                f"({time.perf_counter() - started:.2f} s)"
            )

        demo = cls(
            data=data,
            pool=pool,
            paragraph_vectors=paragraph_vectors,
            bm25=bm25,
            bm25_params=bm25_params,
            mappings=mappings,
            load_notes=notes,
        )
        for note in notes:
            LOGGER.info("%s", note)
        return demo

    @staticmethod
    def _load_paragraphs(system: str, pool: xquad.T3Pool) -> tuple[np.ndarray, str]:
        """Return the paragraph matrix for ``system`` and a log line.

        Encoders read their cache through ``use_cache=True`` while
        ``cache=False`` forbids writing; both paragraph and query-side SIF
        components are checked for existence first, because
        ``t3_paragraph_matrix`` fits and saves a missing one.
        """
        started = time.perf_counter()
        if system in ENCODER_SYSTEMS:
            cache_hit = encoders.cache_paths(system, "t3_xquad", DOC_LANG, "passage")[0].exists()
            matrix, stats = encoders.encode(
                system,
                pool.candidate_texts,
                "passage",
                dataset="t3_xquad",
                lang=DOC_LANG,
                kind_tag="passage",
                use_cache=True,
                cache=False,
                return_stats=True,
            )
            source = "cache" if cache_hit else "encoded (not written)"
            message = (
                f"{system}: {matrix.shape[0]} x {matrix.shape[1]} paragraphs from {source}, "
                f"{stats.n_truncated} truncated at {stats.max_len} tokens "
                f"({time.perf_counter() - started:.2f} s)"
            )
        else:
            for lang, mapped in ((DOC_LANG, False), (QUERY_LANG, True)):
                path = _sif_pc_path(system, lang, mapped)
                if not path.exists():
                    raise FileNotFoundError(
                        f"{path} is missing. The demo is read-only and will not fit a new SIF "
                        "component; rebuild it with the T3 evaluation pipeline first "
                        "(scripts/run_eval.py --task t3_xquad --system "
                        f"{system} --settings {SETTING})."
                    )
            hit = _sif_pc_path(system, DOC_LANG, False).exists()
            matrix, stats = t3_paragraph_matrix(
                system, DOC_LANG, pool.candidate_texts, None, mode="sif"
            )
            if stats.oov_rate:
                message = (
                    f"{system}: {matrix.shape[0]} x {matrix.shape[1]} paragraphs from SIF"
                    f"{' cache' if hit else ''}, {stats.oov_rate:.1%} OOV tokens "
                    f"({time.perf_counter() - started:.2f} s)"
                )
            else:
                message = (
                    f"{system}: {matrix.shape[0]} x {matrix.shape[1]} paragraphs from SIF"
                    f"{' cache' if hit else ''} ({time.perf_counter() - started:.2f} s)"
                )
        if matrix.shape[0] != pool.n_candidates:
            raise RuntimeError(
                f"{system}: {matrix.shape[0]} paragraph vectors for {pool.n_candidates} candidates"
            )
        return np.ascontiguousarray(matrix, dtype=np.float32), message

    def query_for_qid(self, qid: str) -> Query:
        """Return the gold-bearing query for a dataset question."""
        question = self.questions_by_qid.get(qid)
        if question is None:
            raise KeyError(f"unknown question id {qid!r}")
        return Query(
            text=question.question_hi,
            qid=question.qid,
            gold_pid=gold_pid_of(question),
        )

    def resolve_gold_pid(self, qid: str) -> str | None:
        """Return the gold pid of a dataset question, or ``None`` when unknown."""
        question = self.questions_by_qid.get(qid)
        return None if question is None else gold_pid_of(question)

    # -------------------------------------------------------------- retrieval

    def search(self, query: Query, *, translate: bool) -> DemoResponse:
        """Score every loaded system for one question.

        ``translate=False`` scores the Hindi question with the hi->en mapped
        static vectors and the encoders, and translates it with opus for
        ``bm25_mt``.  ``translate=True`` reproduces the X2.2 translate-test
        path: every system scores the NLLB-600M translation with no mapping.
        """
        notes: list[str] = []
        translations: dict[str, tuple[str, str]] = {}
        results: dict[str, SystemResult] = {}

        if not query.text.strip():
            for system in SYSTEMS:
                if system == "bm25_mt" and self.bm25 is None:
                    continue
                if system in DENSE_SYSTEMS and system not in self.paragraph_vectors:
                    continue
                results[system] = SystemResult(system=system, message="Type a Hindi question.")
            return DemoResponse(query=query, translate=translate, results=results)

        if translate:
            # Dense translate-test read the logged t3_tt cache, while bm25_mt
            # reads its own per-model cache (X2.1, X2.2).  The two NLLB files
            # were produced by different runs but were verified to agree on all
            # 1,183 shared questions, so the distinction cannot change a rank.
            translations["dense"] = self.translation_for(query, "nllb600m", path=DENSE_TT_CACHE)
        if self.bm25 is not None:
            bm25_path = BM25_NLLB_CACHE if translate else BM25_OPUS_CACHE
            translations["bm25"] = self.translation_for(
                query, "nllb600m" if translate else None, path=bm25_path
            )

        for system in self.paragraph_vectors:
            results[system] = self._search_dense(
                system, query, translate=translate, translation=translations.get("dense")
            )
        if self.bm25 is not None:
            results["bm25_mt"] = self._search_bm25(
                query, translate=translate, translation=translations.get("bm25")
            )

        ordered = {system: results[system] for system in SYSTEMS if system in results}
        return DemoResponse(
            query=query,
            translate=translate,
            results=ordered,
            translations=translations,
            notes=notes,
        )

    def _search_dense(
        self,
        system: str,
        query: Query,
        *,
        translate: bool,
        translation: tuple[str, str] | None,
    ) -> SystemResult:
        """Score one dense system (encoder or static SIF)."""
        if translate:
            if translation is None:
                return SystemResult(system=system, message="Translation unavailable.")
            text = translation[0]
            lang, mapping = DOC_LANG, None
        else:
            text, lang, mapping = query.text, QUERY_LANG, self.mappings.get(system)

        try:
            if system in ENCODER_SYSTEMS:
                vector = self._encode_encoder_query(system, text)
            else:
                vector = self._encode_static_query(system, text, lang, mapping)
        except Exception as error:  # noqa: BLE001 - surfaced verbatim in the UI
            return SystemResult(system=system, used_text=text, message=f"{type(error).__name__}: {error}")

        if not np.any(vector):
            tokens = len(tokenize(text, lang))
            return SystemResult(
                system=system,
                used_text=text,
                translation=text if translate else None,
                message=(
                    f"No in-vocabulary words: the SIF vector is empty "
                    f"({tokens} token{'s' if tokens != 1 else ''} outside this system's vocabulary)."
                ),
            )

        scores = (vector @ self.paragraph_vectors[system].T)[0]
        return self._result_from_scores(
            system, scores, query, used_text=text, translation=text if translate else None
        )

    def _search_bm25(
        self,
        query: Query,
        *,
        translate: bool,
        translation: tuple[str, str] | None,
    ) -> SystemResult:
        """Score ``bm25_mt`` over the translated question."""
        if self.bm25 is None:
            return SystemResult(system="bm25_mt", message="BM25 index not loaded.")
        if translation is None:
            return SystemResult(system="bm25_mt", message="Translation unavailable.")
        text, _source = translation
        if not text.strip():
            return SystemResult(system="bm25_mt", used_text=text, message="The translation is empty.")

        scores = self.bm25.scores(
            [text], k1=self.bm25_params["k1"], b=self.bm25_params["b"], stopwords=bm25_stopwords()
        )[0]
        if not np.any(scores):
            return SystemResult(
                system="bm25_mt",
                used_text=text,
                translation=text,
                message="No query term occurs in the 10,240-paragraph English pool.",
            )
        return self._result_from_scores("bm25_mt", scores, query, used_text=text, translation=text)

    def _result_from_scores(
        self,
        system: str,
        scores: np.ndarray,
        query: Query,
        *,
        used_text: str,
        translation: str | None,
    ) -> SystemResult:
        """Package the top-5 list and the gold rank from a score vector."""
        top = [(self.pool.candidate_ids[index], float(scores[index])) for index in top_k_indices(scores)]
        rank = None
        if query.gold_pid is not None:
            gold_index = self.position_of_pid.get(query.gold_pid)
            if gold_index is None:
                raise RuntimeError(
                    f"{query.gold_pid!r} is not in the demo pool; the pool and XQuAD disagree"
                )
            rank = gold_rank(scores, gold_index)
        return SystemResult(
            system=system,
            top=top,
            gold_rank=rank,
            gold_pid=query.gold_pid,
            used_text=used_text,
            translation=translation,
            scores=np.asarray(scores, dtype=np.float32),
        )

    def _encode_encoder_query(self, system: str, text: str) -> np.ndarray:
        """Encode one live query, with one CPU retry after a GPU out-of-memory error.

        No ``dataset``/``lang`` is passed: a live query must not be able to touch
        an evaluation cache (D63).
        """
        try:
            return encoders.encode(system, [text], "query", cache=False, use_cache=False)
        except Exception as error:  # noqa: BLE001 - only a real OOM is retried
            if not _is_out_of_memory(error):
                raise
            LOGGER.warning("%s: %s; retrying on CPU", system, error)
            self._pin_cpu(system)
            return encoders.encode(system, [text], "query", cache=False, use_cache=False)

    def _encode_static_query(
        self, system: str, text: str, lang: str, mapping: Any
    ) -> np.ndarray:
        """Compose one static query vector in the space the pool lives in."""
        matrix, _stats = t3_paragraph_matrix(system, lang, [text], mapping, mode="sif")
        return matrix

    def _pin_cpu(self, system: str) -> None:
        """Move one encoder to the CPU for the rest of the session."""
        encoders.release(system)
        self.cpu_pinned.add(system)
        encoders.set_device_override("cpu")

    # ----------------------------------------------------------- translations

    def translation_for(
        self, query: Query, model: str | None, *, path: Path
    ) -> tuple[str, str]:
        """Return ``(translation, source)`` for one question.

        A dataset question uses the translation the logged run used, read from
        ``path`` (never written).  A typed question is translated into the
        demo-only cache for ``model``.  The source string says which happened,
        so the UI can label a logged translation differently from a live one.
        """
        cached = self._logged_cache(path).get(query.text)
        if cached is not None:
            return cached, f"logged run ({path.name})"

        from src import mt as mt_module

        demo_path = demo_mt_cache_path(model)
        translation = mt_module.translate_cached([query.text], demo_path, model=model)[0]
        return translation, f"demo cache ({demo_path.relative_to(REPO_ROOT)})"

    def _logged_cache(self, path: Path) -> dict[str, str]:
        """Return a logged translation TSV, memoized per session, never written."""
        if path not in self._logged:
            self._logged[path] = read_translation_cache(path) if path.exists() else {}
        return self._logged[path]


def _is_out_of_memory(error: BaseException) -> bool:
    """Return whether ``error`` is a CUDA out-of-memory failure."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        torch = None  # type: ignore[assignment]
    if torch is not None and isinstance(error, torch.OutOfMemoryError):
        return True
    return "out of memory" in str(error).lower()


# ---------------------------------------------------------------- rendering


def render_system(result: SystemResult, pool: xquad.T3Pool, *, preview: int = 220) -> str:
    """Return the HTML cell for one system's top-5 list.

    All text is escaped; the gold paragraph is highlighted by pid and its rank
    is shown in the header when the question has a gold.  Pid-to-text lookup is
    done through a local index rather than a linear scan of the pool.
    """
    header = f"<div class='demo-head'><b>{html.escape(result.system)}</b>"
    if result.gold_rank is not None:
        header += f"<span class='demo-rank'>gold rank {result.gold_rank}</span>"
    header += "</div>"

    if not result.ok:
        return (
            "<div class='demo-cell demo-message'>"
            f"{header}<p>{html.escape(result.message)}</p></div>"
        )

    position_of_pid = {candidate: index for index, candidate in enumerate(pool.candidate_ids)}
    rendered = []
    for position, (pid, score) in enumerate(result.top, start=1):
        text = pool.candidate_texts[position_of_pid[pid]]
        is_gold = pid == result.gold_pid
        rendered.append(
            f"<li class='{'demo-gold' if is_gold else ''}'>"
            f"<span class='demo-pos'>{position}</span>"
            f"<span class='demo-pid'>{html.escape(pid)}</span>"
            f"<span class='demo-score'>{score:.4f}</span>"
            f"<span class='demo-gold-tag'>{'GOLD' if is_gold else ''}</span>"
            f"<details><summary>{html.escape(truncate(text, preview))}</summary>"
            f"<p>{html.escape(text)}</p></details>"
            "</li>"
        )
    return f"<div class='demo-cell'>{header}<ol class='demo-list'>{''.join(rendered)}</ol></div>"


def render_translations(response: DemoResponse) -> str:
    """Return the HTML panel that shows which translation each path used."""
    if not response.query.text.strip():
        return ""
    parts = ["<div class='demo-panel'>"]
    if not response.translate:
        parts.append(
            "<p><b>Dense systems</b> (w2v, ft, LaBSE, mE5): the Hindi question, "
            "no translation; w2v/ft use the hi&rarr;en Procrustes mapping.</p>"
        )
    else:
        parts.append(
            "<p><b>Dense systems</b> (w2v, ft, LaBSE, mE5): the NLLB translation below, "
            "no mapping (translate-test).</p>"
        )
    labels = {
        "dense": "NLLB-200-distilled-600M (dense systems)",
        "bm25": (
            "NLLB-200-distilled-600M (bm25_mt)" if response.translate
            else "Helsinki-NLP/opus-mt-hi-en (bm25_mt)"
        ),
    }
    for key, (text, source) in response.translations.items():
        parts.append(
            f"<p><b>{html.escape(labels.get(key, key))}</b> &rarr; "
            f"<code>{html.escape(text)}</code>"
            f"<br><span class='demo-source'>{html.escape(source)}</span></p>"
        )
    if response.translate:
        parts.append(
            "<p class='demo-warn'><b>POST-HOC.</b> This is translate-test inference "
            "(the X2.2 path). It is not part of the frozen comparison and no logged "
            "number is recomputed from it (D63).</p>"
        )
    parts.append("</div>")
    return "".join(parts)


def render_status(response: DemoResponse, *, cpu_pinned: Iterable[str] = ()) -> str:
    """Return the small status line under the results."""
    if not response.query.text.strip():
        return ""
    gold = "with gold" if response.query.has_gold else "typed, no gold"
    bits = [f"question: {gold}"]
    if response.query.qid:
        bits.append(f"qid {html.escape(response.query.qid)}")
    pinned = sorted(cpu_pinned)
    if pinned:
        bits.append("CPU fallback: " + ", ".join(html.escape(system) for system in pinned))
    bits.extend(html.escape(note) for note in response.notes)
    return f"<div class='demo-status'>{' · '.join(bits)}</div>"


# ---------------------------------------------------------------- taxonomy


def load_taxonomy(
    directory: Path | str = TAXONOMY_DIR,
    sources: Sequence[str] = TAXONOMY_SOURCES,
) -> TaxonomyTable:
    """Merge the labelled failure CSVs into one table.

    Only rows that already carry a ``primary_label`` are kept — the demo never
    invents a category (AGENTS.md §3, D60).  The S43 failure files and the S44
    worklist overlap by construction (the worklist is the unique failures of the
    same two systems), so rows are merged on ``(task, system, item_id)`` rather
    than concatenated: the first non-empty value of every label field wins and
    the contributing files are listed in ``source_file``.
    """
    root = Path(directory)
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    per_file: dict[str, int] = {}

    for name in sources:
        path = root / name
        if not path.exists():
            missing.append(str(path))
            continue
        frame = pd.read_csv(path, keep_default_na=False)
        absent = [column for column in TAXONOMY_COLUMNS if column not in frame.columns]
        if absent:
            raise ValueError(f"{path} is missing the columns {absent}")
        frame = frame.copy()
        frame["source_file"] = name
        per_file[name] = len(frame)
        frames.append(frame[list(TAXONOMY_COLUMNS) + ["source_file"]])

    if not frames:
        return TaxonomyTable(pd.DataFrame(), missing, per_file, 0, 0)

    merged = pd.concat(frames, ignore_index=True)
    n_total = len(merged)
    labelled = merged["primary_label"].astype(str).str.strip() != ""
    n_unlabelled = int((~labelled).sum())
    merged = merged[labelled].sort_values(["source_file"]).reset_index(drop=True)

    keys = ["task", "system", "item_id"]
    merged["source_file"] = merged.groupby(keys)["source_file"].transform(
        lambda names: "; ".join(dict.fromkeys(names))
    )
    for column in ("secondary_label", "notes", "annotator"):
        merged[column] = merged[column].astype(str)
        merged[column] = merged.groupby(keys)[column].transform(
            lambda values: next((value for value in values if value.strip()), "")
        )
    merged = merged.drop_duplicates(subset=keys, keep="first").reset_index(drop=True)
    return TaxonomyTable(
        frame=merged,
        missing_files=missing,
        n_rows_per_file=per_file,
        n_unlabelled=n_unlabelled,
        n_duplicates=n_total - n_unlabelled - len(merged),
    )


def filter_taxonomy(
    frame: pd.DataFrame,
    *,
    system: str = "all",
    task: str = "all",
    label: str = "all",
) -> pd.DataFrame:
    """Return the rows matching the three filters (``"all"`` disables one)."""
    selected = frame
    for column, value in (("system", system), ("task", task), ("primary_label", label)):
        if value != "all":
            selected = selected[selected[column] == value]
    return selected.reset_index(drop=True)


def taxonomy_choices(table: TaxonomyTable) -> dict[str, list[str]]:
    """Return the sorted filter values present in the merged table."""
    if table.frame.empty:
        return {"system": [], "task": [], "label": []}
    return {
        "system": ["all", *sorted(table.frame["system"].unique())],
        "task": ["all", *sorted(table.frame["task"].unique())],
        "label": ["all", *sorted(table.frame["primary_label"].unique())],
    }


def taxonomy_summary(table: TaxonomyTable) -> str:
    """Return the summary line shown above the failure browser."""
    if table.frame.empty:
        missing = ", ".join(table.missing_files) or "none"
        return f"No labelled taxonomy rows found. Missing files: {missing}"
    sizes = ", ".join(f"{name}: {count}" for name, count in table.n_rows_per_file.items())
    return (
        f"{len(table.frame)} labelled failures ({sizes}; "
        f"{table.n_unlabelled} unlabelled rows dropped, {table.n_duplicates} duplicates dropped). "
        "The reported kappa 0.444 is a reproducibility check on the codebook."
    )


def taxonomy_table_frame(frame: pd.DataFrame, *, text_limit: int = 160) -> pd.DataFrame:
    """Return the truncated view shown in the table widget."""
    if frame.empty:
        return pd.DataFrame(columns=list(TAXONOMY_COLUMNS) + ["source_file"])
    shown = frame.copy()
    for column in ("query_hi", "gold_en", "retrieved_en"):
        shown[column] = shown[column].map(lambda value: truncate(value, text_limit))
    return shown[
        ["task", "system", "query_hi", "gold_rank", "primary_label", "secondary_label", "notes", "annotator"]
    ]


def taxonomy_detail_html(frame: pd.DataFrame, item_id: str) -> str:
    """Return the full-text detail pane for one labelled failure."""
    if frame.empty:
        return "<div class='demo-panel'>No row selected.</div>"
    matches = frame[frame["item_id"] == item_id]
    if matches.empty:
        return "<div class='demo-panel'>No row selected.</div>"
    row = matches.iloc[0]
    fields = [
        ("task / system", f"{row['task']} / {row['system']}"),
        ("item id", row["item_id"]),
        ("Hindi query", row["query_hi"]),
        ("gold (English)", row["gold_en"]),
        ("retrieved (English)", row["retrieved_en"]),
        ("gold rank", row["gold_rank"]),
        ("primary label", row["primary_label"]),
        ("secondary label", row["secondary_label"] or "—"),
        ("notes", row["notes"] or "—"),
        ("annotator", row["annotator"]),
        ("source file", row["source_file"]),
    ]
    body = "".join(
        f"<dt>{html.escape(label)}</dt><dd>{html.escape(str(value))}</dd>" for label, value in fields
    )
    return f"<div class='demo-panel demo-detail'><dl>{body}</dl></div>"
