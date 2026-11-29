"""X2.5: does paragraph chunking fix the long-paragraph weakness? (D45)

X1.3 found that T3 Recall@1 collapses on the longest gold paragraphs (LaBSE
0.049 in [250,+), mE5 0.512) and that the curve is non-monotone, which points at
long-paragraph pooling and truncation rather than at a monotone "long documents
are harder" story.  This script tests that directly: split each paragraph into
sentences, encode the sentences, and score a paragraph by the max (or the mean
of the top two) similarity over its sentences.

Three questions are answered:

1. **Does chunking help, and where?** Recall@1 for the chunked scorer against
   the whole-paragraph scorer, overall and by gold-paragraph length bucket.  If
   chunking is the fix, its gain must be concentrated in the long buckets.
2. **Is it truncation or pooling?** LaBSE at ``max_len`` 256 truncates 7.26% of
   Hindi paragraphs.  Running LaBSE again at 512 separates "the encoder could
   not see the paragraph" from "mean pooling dilutes the signal".
3. **Does it hold for the static family?** The checklist asks for parity, so the
   same sentence-level SIF scorer is built for `w2v` and `ft`.

Everything runs on the frozen T3 `hi-en` pool, so the comparison is like for like
and the direct rows are the reference.

Usage::

    uv run python analysis/x25_chunking.py --systems me5 labse
    uv run python analysis/x25_chunking.py --systems labse --max-len 512
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import results_log  # noqa: E402
from src.embeddings import encoders  # noqa: E402
from src.metrics import bootstrap_ci, cluster_bootstrap_ci  # noqa: E402
from src.retrieval import score_matrix  # noqa: E402
from src.results_log import gold_clusters  # noqa: E402
from src.tasks import xquad  # noqa: E402
from src.textproc import sentence_split  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
CACHE = REPO_ROOT / "data" / "vectors" / "chunk_cache"
ENCODER_SYSTEMS = ("me5", "labse", "muril")
STATIC_SYSTEMS = ("w2v", "ft", "ft_ref")
SETTING = "hi-en"


def load_pool() -> xquad.T3Pool:
    """Return the frozen T3 `hi-en` pool."""
    data = xquad.load_xquad(
        REPO_ROOT / "data" / "raw" / "xquad", expected_questions=1190, expected_paragraphs=240
    )
    pools = xquad.load_pools(PROCESSED)
    return xquad.build_pool(data, setting=SETTING, pools=pools)


def chunk_paragraphs(texts: list[str], lang: str, *, window: int) -> tuple[list[str], list[np.ndarray]]:
    """Split each paragraph into sentences and group them into ``window``-sentence chunks.

    Returns the flat list of chunks and, per paragraph, the slice of chunk
    indices that belong to it, so a paragraph score can be reduced over exactly
    its own chunks.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    chunks: list[str] = []
    slices: list[np.ndarray] = []
    for text in texts:
        sentences = sentence_split(text, lang) or [text]
        indices = []
        for start in range(0, len(sentences), window):
            chunk = " ".join(sentences[start : start + window]).strip()
            if chunk:
                indices.append(len(chunks))
                chunks.append(chunk)
        if not indices:
            indices = [len(chunks)]
            chunks.append(text)
        slices.append(np.asarray(indices, dtype=np.int64))
    return chunks, slices


def reduce_chunks(scores: np.ndarray, slices: list[np.ndarray], *, how: str, top: int = 2) -> np.ndarray:
    """Reduce a ``(n_queries, n_chunks)`` matrix to ``(n_queries, n_paragraphs)``.

    ``how`` is ``max`` (best chunk) or ``top2`` (mean of the two best rows); a
    single-chunk paragraph reduces to its own score under both.
    """
    n_queries = scores.shape[0]
    out = np.empty((n_queries, len(slices)), dtype=np.float32)
    for column, indices in enumerate(slices):
        block = scores[:, indices]
        if how == "max":
            out[:, column] = block.max(axis=1)
        elif how == "top2":
            if block.shape[1] == 1:
                out[:, column] = block[:, 0]
            else:
                out[:, column] = np.sort(block, axis=1)[:, -2:].mean(axis=1)
        else:
            raise ValueError(f"unknown reduction {how!r}; expected 'max' or 'top2'")
    return out


def encoder_scores(
    system: str, pool: xquad.T3Pool, *, window: int, max_len: int | None, force: bool = False
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return chunked and whole-paragraph score matrices for an encoder."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"w{window}_len{max_len or 'default'}"
    query_path = CACHE / f"{system}__query__{tag}.npy"
    chunk_path = CACHE / f"{system}__chunks__{tag}.npy"
    paragraph_path = CACHE / f"{system}__paragraph__{tag}.npy"

    if query_path.exists() and chunk_path.exists() and paragraph_path.exists() and not force:
        return np.load(query_path), np.load(chunk_path), np.load(paragraph_path)

    query_vectors, query_stats = encoders.encode(
        system,
        pool.query_texts,
        "query",
        max_len=max_len,
        dataset="t3_xquad",
        lang=pool.query_lang,
        kind_tag=f"query{tag}",
        use_cache=not force,
        return_stats=True,
    )
    chunks, slices = chunk_paragraphs(pool.candidate_texts, pool.doc_lang, window=window)
    chunk_vectors, chunk_stats = encoders.encode(
        system,
        chunks,
        "passage",
        max_len=max_len,
        dataset="t3_xquad",
        lang=pool.doc_lang,
        kind_tag=f"chunks{tag}",
        use_cache=not force,
        return_stats=True,
    )
    paragraph_vectors, paragraph_stats = encoders.encode(
        system,
        pool.candidate_texts,
        "passage",
        max_len=max_len,
        dataset="t3_xquad",
        lang=pool.doc_lang,
        kind_tag=f"paragraph{tag}",
        use_cache=not force,
        return_stats=True,
    )
    np.save(query_path, query_vectors)
    np.save(chunk_path, chunk_vectors)
    np.save(paragraph_path, paragraph_vectors)
    metadata = {
        "n_chunks": len(chunks),
        "chunks_per_paragraph_mean": float(np.mean([len(index) for index in slices])),
        "chunk_truncated": chunk_stats.n_truncated,
        "paragraph_truncated": paragraph_stats.n_truncated,
        "paragraph_truncated_fraction": round(paragraph_stats.truncated_fraction, 4),
        "query_truncated": query_stats.n_truncated,
    }
    (CACHE / f"{system}__meta__{tag}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return query_vectors, chunk_vectors, paragraph_vectors


def static_scores(system: str, pool: xquad.T3Pool) -> tuple[np.ndarray, np.ndarray]:
    """Return the query and whole-paragraph matrices for a static system.

    Chunk vectors are built per window in :func:`static_chunk_vectors`, because
    SIF composition is cheap enough to repeat and caching one window's chunks
    for another window would silently compare the wrong things.
    """
    import argparse

    from scripts.run_eval import direction_mapping, t3_paragraph_matrix

    args = argparse.Namespace(system=system, static_root=None)
    if system == "ft_ref":
        mapping = None
    else:
        mapping, _ = direction_mapping(args, system, SETTING, pool.query_lang, pool.doc_lang)
    query_vectors, _ = t3_paragraph_matrix(system, pool.query_lang, pool.query_texts, mapping)
    paragraph_vectors, _ = t3_paragraph_matrix(system, pool.doc_lang, pool.candidate_texts, None)
    return query_vectors, paragraph_vectors


def static_chunk_vectors(system: str, pool: xquad.T3Pool, *, window: int) -> np.ndarray:
    """Return the SIF matrix of sentence chunks at ``window`` for a static system."""
    from scripts.run_eval import t3_paragraph_matrix

    chunks, _ = chunk_paragraphs(pool.candidate_texts, pool.doc_lang, window=window)
    vectors, _ = t3_paragraph_matrix(system, pool.doc_lang, chunks, None)
    return vectors


def gold_lengths(pool: xquad.T3Pool) -> np.ndarray:
    """Return the token length of each query's gold paragraph."""
    paragraphs = xquad.read_pool(PROCESSED / f"t3_pool_{pool.doc_lang}.jsonl")
    lengths = {paragraph.pid: len(paragraph.text.split()) for paragraph in paragraphs}
    return np.asarray([lengths[pool.candidate_ids[g[0]]] for g in pool.gold_indices])


def bucketise(values: np.ndarray) -> np.ndarray:
    """Return the length-bucket label of each value."""
    edges = ((0, 75), (75, 125), (125, 175), (175, 250), (250, 10**9))
    labels = []
    for value in values:
        for low, high in edges:
            if low <= value < high:
                labels.append(f"[{low},{high})")
                break
        else:  # pragma: no cover - the edges cover every positive value
            labels.append("?")
    return np.asarray(labels)


def summarize(frame: pd.DataFrame, pool: xquad.T3Pool, *, lengths: np.ndarray) -> pd.DataFrame:
    """Return Recall@1 by length bucket with gold-paragraph intervals."""
    clusters = gold_clusters(frame)
    buckets = bucketise(lengths)
    rows = []
    for bucket in pd.unique(buckets):
        mask = buckets == bucket
        values = (frame["rank_of_best_gold"].to_numpy()[mask] <= 1).astype(float)
        _, low, high = cluster_bootstrap_ci(values, clusters[mask], n=1000, seed=42)
        rows.append(
            {
                "bucket": bucket,
                "n": int(mask.sum()),
                "recall1": float(values.mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows).sort_values("bucket")


def main(argv: list[str] | None = None) -> int:
    """Score the chunked and whole-paragraph variants and write the comparison."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", default=["me5", "labse"])
    parser.add_argument("--window", nargs="+", type=int, default=[1, 2], help="sentences per chunk")
    parser.add_argument("--max-len", type=int, default=None, help="override the encoder max_len (e.g. 512)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pool = load_pool()
    lengths = gold_lengths(pool)
    print(f"pool: {pool.n_queries} queries, {pool.n_candidates} paragraphs; gold lengths {lengths.min()}-{lengths.max()}")
    rows: list[dict] = []
    bucket_tables: list[pd.DataFrame] = []

    for system in args.systems:
        started = time.perf_counter()
        if system in ENCODER_SYSTEMS:
            query_vectors, chunk_vectors, paragraph_vectors = encoder_scores(
                system, pool, window=max(args.window), max_len=args.max_len, force=args.force
            )
        elif system in STATIC_SYSTEMS:
            query_vectors, paragraph_vectors = static_scores(system, pool)
            chunk_vectors = None
        else:
            raise SystemExit(f"unknown system {system!r}")

        whole = score_matrix(query_vectors, paragraph_vectors)
        whole_ranks = _ranks(whole, pool.gold_indices)
        variants = {"whole_paragraph": whole_ranks}
        for window in args.window:
            if system in ENCODER_SYSTEMS and window != max(args.window):
                # The cached chunks are built at `max(args.window)`; a different
                # window would need its own encoding pass, so it is skipped
                # rather than silently reusing the wrong chunking.
                print(f"  skipping window={window} for {system} (chunks cached at window={max(args.window)})")
                continue
            chunks, slices = chunk_paragraphs(pool.candidate_texts, pool.doc_lang, window=window)
            if system in STATIC_SYSTEMS:
                chunk_vectors = static_chunk_vectors(system, pool, window=window)
            chunk_scores = score_matrix(query_vectors, chunk_vectors)
            if chunk_scores.shape[1] != len(chunks):
                raise RuntimeError(
                    f"{system}: {chunk_scores.shape[1]} chunk columns for {len(chunks)} chunks; "
                    "the cache does not match this window"
                )
            for how in ("max", "top2"):
                reduced = reduce_chunks(chunk_scores, slices, how=how)
                variants[f"chunk{window}_{how}"] = _ranks(reduced, pool.gold_indices)

        for name, ranks in variants.items():
            overall = float(np.mean(ranks <= 1))
            frame = pd.DataFrame(
                {
                    "query_id": pool.query_ids,
                    "gold_ids": [[pool.candidate_ids[index] for index in gold] for gold in pool.gold_indices],
                    "rank_of_best_gold": ranks,
                    "top1": ranks <= 1,
                    "top5": ranks <= 5,
                    "rr": 1.0 / ranks,
                    "n_candidates": pool.n_candidates,
                }
            )
            length_tag = f"len{args.max_len}" if args.max_len else "len256"
            tag = f"chunk-{name}-{length_tag}" if name != "whole_paragraph" else f"chunk-whole-{length_tag}"
            note = (
                f"variant={name} window={max(args.window)} "
                f"max_len={args.max_len or 'default'} pool={pool.n_candidates} ci_unit=gold_paragraph"
            )
            if not args.no_log:
                results_log.write_per_item("t3_xquad", f"{system}-{tag}", SETTING, frame, results_dir=args.results_dir)
                scores = frame["rank_of_best_gold"].to_numpy(dtype=float)
                for metric, values in (
                    ("Recall@1", (scores <= 1).astype(float)),
                    ("Recall@5", (scores <= 5).astype(float)),
                    ("MRR", 1.0 / scores),
                ):
                    mean, low, high = bootstrap_ci(values, n=1000, seed=42)
                    results_log.append_result(
                        {
                            "system": f"{system}-{tag}",
                            "task": "t3_xquad",
                            "setting": SETTING,
                            "metric": metric,
                            "value": mean,
                            "ci_low": low,
                            "ci_high": high,
                            "n_items": len(values),
                            "runtime_s": round(time.perf_counter() - started, 1),
                            "notes": note,
                        },
                        results_dir=args.results_dir,
                    )
            table = summarize(frame, pool, lengths=lengths).assign(system=system, variant=name)
            bucket_tables.append(table)
            rows.append(
                {
                    "system": system,
                    "variant": name,
                    "window": max(args.window),
                    "max_len": args.max_len,
                    "recall1": overall,
                    "recall5": float(np.mean(ranks <= 5)),
                    "mrr": float(np.mean(1.0 / ranks)),
                }
            )
            print(f"  {system:6s} {name:16s} R@1={overall:.4f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "x25_chunking.csv", index=False)
    buckets = pd.concat(bucket_tables, ignore_index=True)
    buckets.to_csv(args.output_dir / "x25_chunking_by_length.csv", index=False)
    print(f"\nwrote {args.output_dir / 'x25_chunking.csv'} and x25_chunking_by_length.csv")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return 0


def _ranks(scores: np.ndarray, gold: list[list[int]]) -> np.ndarray:
    """Return the per-query rank of the best gold item."""
    from src.rankers import rank_from_scores

    return rank_from_scores(scores, gold).ranks


if __name__ == "__main__":
    sys.exit(main())
