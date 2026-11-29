"""BM25 ranking baselines (S17 for T2, S29 for T3) and their X2.3 tuning.

``rank_bm25.BM25Okapi`` with the documented defaults (``k1=1.5``, ``b=0.75``),
tokens from ``src.textproc.tokenize``, no stemming and no stopword list.  BM25 is
lexical, so it runs on the *same* candidate text for every query: a query is
compared with candidates in one language only and cross-lingual settings go
through machine translation first (``bm25_mt``).

The ranker is returned through the same :class:`~src.tasks.parallel.RetrievalResult`
shape as cosine retrieval so per-item logging and metrics are shared.

X2.3 adds :class:`BM25Corpus`, which tokenizes once and reuses the tokenized pool
across a grid of ``k1``/``b``.  The previous code re-tokenized the whole candidate
pool on every call, so a 16-configuration grid cost 16 tokenizations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from src.retrieval import rank_of_gold
from src.tasks.parallel import RetrievalResult
from src.textproc import tokenize

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_CONFIG_PATH = REPO_ROOT / "configs" / "models.yaml"

LOGGER = logging.getLogger("rankers")


def load_config(path: Path = MODELS_CONFIG_PATH) -> dict[str, Any]:
    """Load ``configs/models.yaml``."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def bm25_settings(config: dict[str, Any] | None = None) -> dict[str, float]:
    """Return ``{"k1": ..., "b": ...}`` from ``configs/models.yaml``."""
    if config is None:
        config = load_config()
    settings = dict(config["baselines"]["bm25"])
    return {"k1": float(settings["k1"]), "b": float(settings["b"])}


def bm25_stopwords(config: dict[str, Any] | None = None) -> set[str]:
    """Return the configured Hindi stopword list (empty by default, X2.3)."""
    models = load_config() if config is None else config
    return {str(word) for word in (models["baselines"]["bm25"].get("stopwords_hi") or [])}


def tokenize_for_bm25(text: str, lang: str, *, stopwords: set[str] | None = None) -> list[str]:
    """Tokenize one text, optionally dropping configured stopwords."""
    tokens = tokenize(text, lang)
    if stopwords:
        return [token for token in tokens if token not in stopwords]
    return tokens


@dataclass
class BM25Corpus:
    """A tokenized candidate pool that can be re-scored under many ``k1``/``b``.

    ``rank_bm25`` scores one query at a time in Python, which is 27 s for a
    1,190-by-10,240 matrix, so a 24-configuration grid would take hours.  The
    statistics that depend only on the *documents* (document lengths, average
    length, term frequencies, idf) are computed once here, and :meth:`scores`
    evaluates the same BM25 formula in numpy over all queries at once.

    The formula is exactly ``rank_bm25.BM25Okapi.get_scores`` (ATIRE BM25 with
    the epsilon idf floor); :func:`bm25_scores` keeps the library path, and
    ``tests/test_rankers.py`` asserts the two agree.
    """

    candidates: list[list[str]]
    lang: str
    n_documents: int
    # The five fields that make up ``rank_bm25.BM25Okapi``'s document statistics.
    doc_term_freqs: list[dict[str, int]] | None = None
    doc_lengths: np.ndarray | None = None
    avgdl: float = 0.0
    idf: dict[str, float] | None = None

    @classmethod
    def build(
        cls, candidates: Sequence[str], *, lang: str, stopwords: set[str] | None = None
    ) -> "BM25Corpus":
        """Tokenize ``candidates`` once and precompute the document statistics."""
        if not candidates:
            raise ValueError("candidates must not be empty")
        tokenized = [tokenize_for_bm25(text, lang, stopwords=stopwords) for text in candidates]
        model = BM25Okapi(tokenized)
        return cls(
            candidates=tokenized,
            lang=lang,
            n_documents=len(tokenized),
            doc_term_freqs=model.doc_freqs,
            doc_lengths=np.asarray(model.doc_len, dtype=np.float64),
            avgdl=float(model.avgdl),
            idf=dict(model.idf),
        )

    def scores(
        self,
        queries: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        stopwords: set[str] | None = None,
        chunk: int = 512,
    ) -> np.ndarray:
        """Return the ``(n_queries, n_documents)`` score matrix for one configuration.

        ``chunk`` bounds how many queries are scored at once so memory stays flat.
        """
        if not queries:
            raise ValueError("queries must not be empty")
        if chunk < 1:
            raise ValueError("chunk must be >= 1")
        if self.doc_term_freqs is None or self.doc_lengths is None or self.idf is None:
            raise RuntimeError("BM25Corpus was not built with BM25Corpus.build")

        tokenized_queries = [tokenize_for_bm25(text, self.lang, stopwords=stopwords) for text in queries]
        # Every query term that exists in the corpus, with its idf.
        vocabulary = sorted({term for tokens in tokenized_queries for term in tokens if term in self.idf})
        column = {term: index for index, term in enumerate(vocabulary)}

        # term_freq[v, d] and the length-normalisation denominator, both document-only.
        doc_len = self.doc_lengths
        norm = k1 * (1.0 - b + b * doc_len / max(self.avgdl, 1e-9))
        term_freq = np.zeros((len(vocabulary), self.n_documents), dtype=np.float32)
        for document, freqs in enumerate(self.doc_term_freqs):
            for term, count in freqs.items():
                position = column.get(term)
                if position is not None:
                    term_freq[position, document] = count
        idf = np.asarray([self.idf[term] for term in vocabulary], dtype=np.float32)
        weight = (term_freq * (k1 + 1.0)) / (term_freq + norm[None, :])
        del term_freq

        scores = np.empty((len(queries), self.n_documents), dtype=np.float32)
        for start in range(0, len(queries), chunk):
            stop = min(start + chunk, len(queries))
            block = np.zeros((stop - start, self.n_documents), dtype=np.float32)
            for offset, tokens in enumerate(tokenized_queries[start:stop]):
                for term in tokens:
                    position = column.get(term)
                    if position is not None:
                        block[offset] += idf[position] * weight[position]
            scores[start:stop] = block
        return scores


def bm25_scores(
    queries: Sequence[str],
    candidates: Sequence[str],
    *,
    lang: str,
    k1: float = 1.5,
    b: float = 0.75,
    chunk: int = 512,
    stopwords: set[str] | None = None,
) -> np.ndarray:
    """Return a ``(n_queries, n_candidates)`` BM25 score matrix in float32.

    Both sides are tokenized with the shared tokenizer (``AGENTS.md`` §10.1), so
    Devanagari words are never split at a matra.  An all-zero query scores zero
    against every candidate rather than raising.
    """
    corpus = BM25Corpus.build(candidates, lang=lang, stopwords=stopwords)
    return corpus.scores(queries, k1=k1, b=b, stopwords=stopwords, chunk=chunk)


def rank_from_scores(scores: np.ndarray, gold_indices: Sequence[Sequence[int]]) -> RetrievalResult:
    """Return per-item outcomes for a full score matrix.

    Ties are handled exactly like the cosine path: :func:`rank_of_gold` counts
    the candidates strictly above the best gold score, so an exact tie for first
    place ranks 1.
    """
    if scores.ndim != 2:
        raise ValueError("scores must be a 2-D matrix")
    if scores.shape[0] != len(gold_indices):
        raise ValueError(f"{scores.shape[0]} score rows but {len(gold_indices)} gold entries")
    n_queries, n_candidates = scores.shape
    ranks = np.empty(n_queries, dtype=np.int64)
    best_index = np.empty(n_queries, dtype=np.int64)
    best_score = np.empty(n_queries, dtype=np.float32)
    gold_score = np.empty(n_queries, dtype=np.float32)
    for index, gold in enumerate(gold_indices):
        row = scores[index]
        ranks[index] = rank_of_gold(row, gold)
        best_index[index] = int(np.argmax(row))
        best_score[index] = float(row.max())
        gold_score[index] = float(row[list(gold)].max())
    return RetrievalResult(
        ranks=ranks,
        best_index=best_index,
        best_score=best_score,
        gold_score=gold_score,
        n_candidates=n_candidates,
    )


def bm25_rank(
    queries: Sequence[str],
    candidates: Sequence[str],
    gold_indices: Sequence[Sequence[int]],
    *,
    lang: str,
    config: dict[str, Any] | None = None,
    chunk: int = 512,
) -> RetrievalResult:
    """Rank ``candidates`` for each query with BM25 and compute per-item outcomes."""
    if len(queries) != len(gold_indices):
        raise ValueError(f"{len(queries)} queries but {len(gold_indices)} gold entries")
    settings = bm25_settings(config)
    matrix = bm25_scores(
        queries,
        candidates,
        lang=lang,
        k1=settings["k1"],
        b=settings["b"],
        chunk=chunk,
        stopwords=bm25_stopwords(config),
    )
    return rank_from_scores(matrix, gold_indices)
