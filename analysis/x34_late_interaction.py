"""X3.4: late interaction for static vectors on T3.

A sentence vector is one number per dimension, so a query averaged by SIF and a
paragraph averaged the same way can only be compared as bags.  Late interaction
keeps the words apart:

    score(q, d) = sum_i idf(q_i) * max_j cos(map(q_i), d_j)

which is ColBERT's scoring with static word vectors in place of contextual ones.
It directly tests the report's "averaging dilutes the query" explanation, because
a diluted query is exactly what per-word maxima do not have.

The efficient computation the checklist prescribes: do **not** materialise a
vector per document word.  Compute each query word's similarity to the *whole*
candidate vocabulary once (``n_query_words x n_vocab``), then for each document
take the maximum over its word ids, paying ``O(n_vocab)`` per document instead of
``O(n_doc_words x d)``.

IDF comes from the ``distractor`` shard, which is the background text the pool was
drawn from, so it is estimated on text the questions never touched.

Usage::

    uv run python analysis/x34_late_interaction.py --system ft
    uv run python analysis/x34_late_interaction.py --system w2v --setting hi-hi
"""

from __future__ import annotations

import argparse
import json
import math
import types
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import results_log  # noqa: E402
from src.embeddings import align, static  # noqa: E402
from src.metrics import bootstrap_ci  # noqa: E402
from src.tasks import xquad  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
IDF_LIMIT = 50_000


def load_miracl_pool_cached():
    """Load the cached T3b pool (``data/vectors/miracl_pool.jsonl``).

    Rebuilding it means iterating the 506k-passage corpus, so the evaluation
    path caches it once and every analysis reads the same pool (D21).
    """
    path = REPO_ROOT / "data" / "vectors" / "miracl_pool.jsonl"
    with path.open(encoding="utf-8") as handle:
        record = json.loads(handle.readline())
    return types.SimpleNamespace(
        query_texts=record["query_texts"],
        candidate_texts=record["passage_texts"],
        gold_indices=record["gold_indices"],
        n_queries=len(record["query_texts"]),
        n_candidates=len(record["passage_texts"]),
    )


def build_idf(lang: str, limit: int = IDF_LIMIT) -> tuple[dict[str, float], float]:
    """Estimate IDF over the distractor shard, the pool's background text (X3.4)."""
    path = PROCESSED / f"wiki.{lang}.para.tsv"
    document_frequency: Counter[str] = Counter()
    documents = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if line_number >= limit:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            documents += 1
            document_frequency.update(set(tokenize(parts[1], lang)))
    if documents == 0:
        raise SystemExit(f"no documents read from {path}")
    return (
        {word: math.log((1 + documents) / (1 + count)) + 1.0 for word, count in document_frequency.items()},
        float(documents),
    )


def default_idf(documents: float) -> float:
    """IDF for a word absent from the background shard (the largest possible)."""
    return math.log(1.0 + documents) + 1.0


def late_interaction_scores(
    query_tokens: list[list[str]],
    query_rows: list[list[int]],
    document_words: list[list[int]],
    similarity: np.ndarray,
    idf: dict[str, float],
    documents: float,
) -> np.ndarray:
    """Return the ``(n_queries, n_documents)`` late-interaction score matrix.

    ``score(q, d) = sum_i idf(q_i) * max_j cos(map(q_i), d_j)``, with the weights
    normalised over the query so a longer question does not score higher by
    construction.  ``similarity`` holds each distinct query word's cosine to the
    whole candidate vocabulary, so a document costs a gather and a max over its
    word ids instead of a dot product per document word (the checklist's point).

    The per-document maxima are vectorised with ``reduceat`` over a flat array of
    document word ids: a Python loop over 1,190 x 10,240 pairs takes minutes,
    while this takes seconds.  ``offsets`` marks where each document starts, and
    documents with no in-vocabulary word are handled separately because
    ``reduceat`` cannot express an empty range.

    Args:
        query_tokens: tokenised queries, for the IDF lookup.
        query_rows: for each query, the rows of ``similarity`` its words occupy.
        document_words: each document as candidate-vocabulary ids.
        similarity: ``(n_distinct_query_words, n_vocab)`` cosines.
        idf: IDF per vocabulary word.
        documents: background document count for the unseen-word fallback.
    """
    unseen = default_idf(documents)
    n_queries = len(query_tokens)
    n_documents = len(document_words)

    # Flatten the documents once, remembering where each one starts.
    lengths = np.asarray([len(word_ids) for word_ids in document_words], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    flat = (
        np.concatenate([np.asarray(word_ids, dtype=np.int64) for word_ids in document_words])
        if lengths.sum()
        else np.empty(0, dtype=np.int64)
    )
    nonempty = lengths > 0

    scores = np.zeros((n_queries, n_documents), dtype=np.float32)
    for index, (words, rows) in enumerate(zip(query_tokens, query_rows)):
        if not rows:
            continue
        weights = np.asarray([idf.get(word, unseen) for word in words], dtype=np.float32)
        weights /= weights.sum()
        for weight, row_index in zip(weights, rows):
            row = similarity[row_index]
            maxima = np.maximum.reduceat(row[flat], offsets[nonempty])
            scores[index, nonempty] += weight * maxima
    return scores


def ranks_from_scores(scores: np.ndarray, gold_indices: list[list[int]]) -> np.ndarray:
    """Return the 1-based rank of the best gold document for each query."""
    ranks = np.empty(scores.shape[0], dtype=np.int64)
    for index, golds in enumerate(gold_indices):
        best = int(np.min([int(np.sum(scores[index] > scores[index, gold])) + 1 for gold in golds]))
        ranks[index] = best
    return ranks


def main(argv: list[str] | None = None) -> int:
    """Run late interaction on T3 for one static system and setting."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default="ft", choices=sorted(static.SYSTEMS))
    parser.add_argument("--setting", default="hi-en")
    parser.add_argument("--task", default="t3_xquad", choices=("t3_xquad", "t3b_miracl"))
    parser.add_argument("--static-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    root = static.STATIC_ROOT if args.static_root is None else args.static_root
    if args.task == "t3b_miracl":
        # T3b is monolingual Hindi; the setting is fixed by the task.
        args.setting = "hi-hi"
        pool = load_miracl_pool_cached()
    else:
        # Same construction run_eval.py uses, so the pool is the shared one (D21).
        data_config = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
        xquad_config = data_config["xquad"]
        xquad_data = xquad.load_xquad(
            REPO_ROOT / xquad_config["dir"],
            expected_questions=int(xquad_config["expected_questions"]),
            expected_paragraphs=int(xquad_config["expected_paragraphs"]),
        )
        pool = xquad.build_pool(xquad_data, setting=args.setting, pools=xquad.load_pools(PROCESSED))
    query_lang, document_lang = args.setting.split("-")
    print(f"pool: {pool.n_queries} queries, {pool.n_candidates} documents", flush=True)

    source_vectors = static.load(args.system, query_lang, static_root=root)
    target_vectors = static.load(args.system, document_lang, static_root=root)

    # The shared candidate vocabulary is the document vocabulary for T3, so both
    # the IDF table and the similarity matrix live on it.
    candidate_words = [
        line.rstrip("\n")
        for line in (PROCESSED / f"candidates_{document_lang}.txt").open(encoding="utf-8")
        if line.strip()
    ]
    word_index = {word: index for index, word in enumerate(candidate_words)}
    candidate_matrix = align.l2_normalize(static.vector_matrix(target_vectors, candidate_words))

    # Map query words into the document space when the languages differ (S26).
    if query_lang != document_lang:
        pairs = align.read_pairs(REPO_ROOT / "data" / "raw" / "muse" / f"{query_lang}-{document_lang}.0-5000.txt")
        mapping, _ = align.fit_mapping(source_vectors, target_vectors, pairs)
    else:
        mapping = None

    query_tokens = [
        [word for word in tokenize(text, query_lang) if word in source_vectors]
        for text in pool.query_texts
    ]
    # One similarity matrix per distinct query word, not per query.
    distinct = sorted({word for row in query_tokens for word in row})
    print(f"{len(distinct)} distinct query words", flush=True)
    distinct_vectors = static.vector_matrix(source_vectors, distinct)
    if mapping is not None:
        distinct_vectors = align.apply_mapping(distinct_vectors, mapping)
    distinct_vectors = align.l2_normalize(distinct_vectors)
    similarity_of = {word: index for index, word in enumerate(distinct)}
    similarity = np.empty((len(distinct), len(candidate_words)), dtype=np.float32)
    chunk = 512
    for start in range(0, len(distinct), chunk):
        stop = min(start + chunk, len(distinct))
        similarity[start:stop] = distinct_vectors[start:stop] @ candidate_matrix.T
    print(f"similarity matrix {similarity.shape} in {time.perf_counter() - started:.0f}s", flush=True)

    idf, documents = build_idf(document_lang)
    document_words = [
        [word_index[word] for word in tokenize(text, document_lang) if word in word_index]
        for text in pool.candidate_texts
    ]
    query_rows = [[similarity_of[word] for word in row] for row in query_tokens]

    scores = late_interaction_scores(
        query_tokens, query_rows, document_words, similarity, idf, documents
    )
    print(f"scored in {time.perf_counter() - started:.0f}s", flush=True)

    ranks = ranks_from_scores(scores, pool.gold_indices)
    # T3b is a ranked-retrieval task logged at 10, so emit the same cut-offs or
    # the rows cannot be compared with the other T3b systems.
    cut = 10 if args.task == "t3b_miracl" else 5
    recall1 = float(np.mean(ranks <= 1))
    recall5 = float(np.mean(ranks <= cut))
    mrr = float(np.mean(np.where(ranks <= cut, 1.0 / ranks, 0.0)))
    _, low, high = bootstrap_ci((ranks <= 1).astype(float), n=args.n_boot)
    print(
        f"{args.system} {args.setting} late interaction: "
        f"Recall@1={recall1:.4f} [{low:.4f}, {high:.4f}] Recall@{cut}={recall5:.4f} MRR@{cut}={mrr:.4f}"
    )

    row = {
        "system": f"{args.system}-late",
        "setting": args.setting,
        "recall1": recall1,
        "recall5": recall5,
        "mrr": mrr,
        "ci_low": low,
        "ci_high": high,
        "n_queries": pool.n_queries,
        "n_candidates": pool.n_candidates,
        "runtime_s": round(time.perf_counter() - started, 1),
    }
    slug = "t3b" if args.task == "t3b_miracl" else "t3"
    pd.DataFrame([row]).to_csv(
        args.output_dir / f"x34_late_{args.system}_{slug}_{args.setting}.csv", index=False
    )

    if not args.no_log:
        metric_names = (
            ("Recall@1", recall1), (f"Recall@{cut}", recall5), (f"MRR@{cut}", mrr)
        )
        for metric, value in metric_names:
            results_log.append_result(
                {
                    "system": f"{args.system}-late",
                    "task": args.task,
                    "setting": args.setting,
                    "metric": metric,
                    "value": value,
                    "ci_low": low if metric == "Recall@1" else None,
                    "ci_high": high if metric == "Recall@1" else None,
                    "n_items": pool.n_queries,
                    "runtime_s": row["runtime_s"],
                    "notes": f"late interaction, idf from distractor shard ({int(documents)} docs)",
                },
                results_dir=args.results_dir,
            )
    summary = {"system": args.system, "setting": args.setting, **{k: row[k] for k in ("recall1", "recall5", "mrr")}}
    (args.output_dir / f"x34_late_summary_{args.system}_{args.setting}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
