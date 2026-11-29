"""X2.4: does fusing BM25 with a dense retriever beat the best single system?

The components are the direct dense run, the translate-test dense run and the
BM25 retriever (over NLLB translations for `hi-en`).  Two fusion methods are
tried: reciprocal rank fusion and a per-query z-scored weighted sum.

**Tuning is cross-fit**, as the checklist requires: the fusion weight and the RRF
``k`` are chosen on one half of the queries and scored on the other, then the
halves are swapped and the scores pooled, so every query is scored by parameters
that never saw it.  Without that, a weighted sum tuned on the same queries would
show an optimistic gain for the same reason X2.3's BM25 grid did.

The X1.1 oracle (0.744 Recall@1 for `hi-en`) is the ceiling: no fusion of these
components can beat the per-query best rank.

Usage::

    uv run python analysis/x24_fusion.py --systems me5 labse ft w2v
    uv run python analysis/x24_fusion.py --systems me5 --methods rrf zscore
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import fusion, rankers, results_log  # noqa: E402
from src.embeddings import align, encoders, sentence_vectors, static  # noqa: E402
from src.metrics import bootstrap_ci  # noqa: E402
from src.retrieval import score_matrix  # noqa: E402
from src.tasks import parallel, xquad  # noqa: E402

LOGGER = __import__("logging").getLogger("x24_fusion")

PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
CACHE = REPO_ROOT / "data" / "vectors" / "fusion_cache"

WEIGHT_GRID = (0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0)
RRF_K_GRID = (10, 20, 40, 60, 100)
DENSE_SYSTEMS = ("me5", "labse", "muril", "w2v", "ft", "ft_ref")


def recall1(ranks: np.ndarray) -> float:
    """Return Recall@1."""
    return float(np.mean(ranks <= 1))


def fold_assignment(n_items: int, *, seed: int) -> np.ndarray:
    """Return a seeded 2-fold split."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_items)
    assignment = np.empty(n_items, dtype=np.int64)
    assignment[order] = np.arange(n_items) % 2
    return assignment


def _load_xquad():
    return xquad.load_xquad(
        REPO_ROOT / "data" / "raw" / "xquad", expected_questions=1190, expected_paragraphs=240
    ), xquad.load_pools(PROCESSED)


def dense_scores(system: str, setting: str, *, force: bool = False) -> np.ndarray:
    """Return (and cache) the ``(n_queries, n_candidates)`` dense cosine matrix.

    Recomputing a 1,190 x 10,240 matrix is cheap in memory (49 MB) but the
    encoders and the SIF pipeline are not, so the matrix is cached per
    ``(system, setting)`` and reused across fusion configurations.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{system}__{setting}.npy"
    if path.exists() and not force:
        return np.load(path)

    data, pools = _load_xquad()
    pool = xquad.build_pool(data, setting=setting, pools=pools)
    if system in ("me5", "labse", "muril"):
        query_vectors = encoders.encode(
            system, pool.query_texts, "query", dataset="t3_xquad", lang=pool.query_lang, kind_tag="query"
        )
        candidate_vectors = encoders.encode(
            system, pool.candidate_texts, "passage", dataset="t3_xquad", lang=pool.doc_lang, kind_tag="passage"
        )
        matrix = score_matrix(query_vectors, candidate_vectors)
    else:
        matrix = _static_scores(system, pool.query_texts, pool.candidate_texts, query_lang=pool.query_lang,
                                doc_lang=pool.doc_lang, setting=pool.setting)
    np.save(path, matrix)
    return matrix


def _static_scores(
    system: str,
    query_texts: list[str],
    candidate_texts: list[str],
    *,
    query_lang: str,
    doc_lang: str,
    setting: str,
) -> np.ndarray:
    """Return the dense matrix of a static system via `run_eval`'s SIF helpers.

    Importing the helpers rather than copying them keeps one definition of the
    SIF and Procrustes pipeline; a copy here would silently drift from the logged
    frozen rows.  The mapping is fitted only when the two sides differ in
    language, exactly as `run_t3_static` does.
    """
    import argparse

    from scripts.run_eval import direction_mapping, t3_paragraph_matrix

    args = argparse.Namespace(system=system, static_root=None)
    if query_lang == doc_lang:
        query_mapping = None
        notes = "none (same language)"
    elif system == "ft_ref":
        query_mapping = None
        notes = "none (pretrained aligned)"
    else:
        query_mapping, n_used = direction_mapping(args, system, setting, query_lang, doc_lang)
        notes = f"{n_used} pairs"
    query_vectors, _ = t3_paragraph_matrix(system, query_lang, query_texts, query_mapping)
    candidate_vectors, _ = t3_paragraph_matrix(system, doc_lang, candidate_texts, None)
    LOGGER.info("static %s %s: mapping %s", system, setting, notes)
    return score_matrix(query_vectors, candidate_vectors)


def translate_test_scores(system: str, *, force: bool = False) -> np.ndarray:
    """Return (and cache) the dense matrix of the NLLB translate-test run."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{system}__hi-en_tt.npy"
    if path.exists() and not force:
        return np.load(path)

    from src import mt

    data, pools = _load_xquad()
    pool = xquad.build_pool(data, setting="hi-en", pools=pools)
    translations = mt.translate_cached(
        pool.query_texts,
        mt.variant_cache_path(PROCESSED / "xquad_hi2en.tsv", "nllb600m"),
        model="nllb600m",
    )
    if system in ("me5", "labse", "muril"):
        query_vectors = encoders.encode(
            system, translations, "query", dataset="t3_xquad_tt", lang="en", kind_tag="query"
        )
        candidate_vectors = encoders.encode(
            system, pool.candidate_texts, "passage", dataset="t3_xquad", lang="en", kind_tag="passage"
        )
        matrix = score_matrix(query_vectors, candidate_vectors)
    else:
        # Translate-test means the query is already English, so no mapping is
        # fitted: the translated text lives in the document space.
        matrix = _static_scores(
            system, translations, pool.candidate_texts, query_lang="en", doc_lang="en", setting="hi-en"
        )
    np.save(path, matrix)
    return matrix


def bm25_scores_hi_en(*, force: bool = False) -> np.ndarray:
    """Return (and cache) BM25 over the NLLB-translated Hindi questions."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "bm25_nllb__hi-en.npy"
    if path.exists() and not force:
        return np.load(path)

    data, pools = _load_xquad()
    pool = xquad.build_pool(data, setting="hi-en", pools=pools)
    from src import mt

    translations = mt.translate_cached(
        pool.query_texts,
        mt.variant_cache_path(PROCESSED / "xquad_hi2en.tsv", "nllb600m"),
        model="nllb600m",
    )
    corpus = rankers.BM25Corpus.build(pool.candidate_texts, lang="en")
    matrix = corpus.scores(translations, k1=1.5, b=0.75)
    np.save(path, matrix)
    return matrix


def gold_indices_hi_en() -> list[list[int]]:
    """Return the gold indices of the `hi-en` pool."""
    data, pools = _load_xquad()
    return xquad.build_pool(data, setting="hi-en", pools=pools).gold_indices


def cross_fit_weights(
    components: list[np.ndarray],
    gold: list[list[int]],
    *,
    method: str,
    seed: int,
    grid: list[tuple],
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Choose fusion parameters on one fold, score the other, then swap.

    Returns:
        pooled ranks, the audit table, and the parameters chosen per fold.
    """
    n_queries = components[0].shape[0]
    fold_of = fold_assignment(n_queries, seed=seed)
    pooled = np.empty(n_queries, dtype=np.int64)
    audit: list[dict] = []
    chosen: dict[str, str] = {}

    scored: dict[tuple, np.ndarray] = {}
    for params in grid:
        if method == "zscore":
            weights, k = params, fusion.DEFAULT_RRF_K
        else:
            weights, k = None, params[0]
        fused = fusion.fuse(components, method=method, weights=weights, k=k)
        scored[params] = rankers.rank_from_scores(fused, gold).ranks
        for fold in range(2):
            mask = fold_of == fold
            audit.append(
                {"method": method, "params": str(params), "fold": fold, "recall1": recall1(scored[params][mask])}
            )

    for fold in range(2):
        held_out = fold_of == fold
        training = ~held_out
        best = max(scored, key=lambda params: recall1(scored[params][training]))
        pooled[held_out] = scored[best][held_out]
        chosen[f"fold{fold}"] = str(best)
    return pooled, pd.DataFrame(audit), chosen


def weight_grid(n_components: int) -> list[tuple]:
    """Return the z-score weight grid: ``(dense_weight, dense_weight, bm25_weight)``.

    The direct and translate-test components are given the same weight and swept
    against BM25's, which keeps the search at seven configurations instead of a
    full simplex over three weights.  Each tuple is normalised inside
    :func:`src.fusion.zscore_fusion`, so only the ratio matters.
    """
    if n_components == 2:
        return [(weight, 1.0 - weight) for weight in WEIGHT_GRID]
    return [(weight, weight, 1.0 - weight) for weight in WEIGHT_GRID]


def main(argv: list[str] | None = None) -> int:
    """Fuse components for each requested system and log the pooled rows."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", default=["me5", "labse", "ft", "w2v"])
    parser.add_argument("--methods", nargs="+", default=["rrf", "zscore"], choices=fusion.SUPPORTED_METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--force", action="store_true", help="recompute the cached score matrices")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gold = gold_indices_hi_en()
    bm25 = bm25_scores_hi_en(force=args.force)
    # The X1.1 oracle is the per-query minimum rank over the components, which is
    # what any fusion of them could reach.
    fold_audit: list[pd.DataFrame] = []
    rows: list[dict] = []

    for system in args.systems:
        direct = dense_scores(system, "hi-en", force=args.force)
        tt = translate_test_scores(system, force=args.force)
        components = [direct, tt, bm25]
        names = ["direct", "translate_test", "bm25"]
        oracle_ranks = np.min(
            [rankers.rank_from_scores(matrix, gold).ranks for matrix in components], axis=0
        )
        print(
            f"\n{system}: direct R@1={recall1(rankers.rank_from_scores(direct, gold).ranks):.4f} "
            f"tt={recall1(rankers.rank_from_scores(tt, gold).ranks):.4f} "
            f"bm25={recall1(rankers.rank_from_scores(bm25, gold).ranks):.4f} "
            f"oracle={recall1(oracle_ranks):.4f}"
        )

        for method in args.methods:
            started = time.perf_counter()
            if method == "rrf":
                grid = [(k,) for k in RRF_K_GRID]
            else:
                grid = weight_grid(len(components))
            pooled, audit, chosen = cross_fit_weights(components, gold, method=method, seed=args.seed, grid=grid)
            audit = audit.assign(system=system)
            fold_audit.append(audit)

            tag = f"fusion-{method}"
            note = (
                f"components={'+'.join(names)} method={method} "
                f"chosen={'|'.join(f'{key}:{value}' for key, value in chosen.items())} "
                f"crossfit=2folds seed={args.seed} oracle_r1={recall1(oracle_ranks):.4f}"
            )
            frame = pd.DataFrame(
                {
                    "query_id": _query_ids(),
                    "gold_ids": _gold_pids(),
                    "rank_of_best_gold": pooled,
                    "top1": pooled <= 1,
                    "top5": pooled <= 5,
                    "rr": 1.0 / pooled,
                    "n_candidates": int(direct.shape[1]),
                }
            )
            if not args.no_log:
                path = results_log.write_per_item(
                    "t3_xquad", f"{system}-{tag}", "hi-en", frame, results_dir=args.results_dir
                )
                print(f"  wrote {path}")
                scores = frame["rank_of_best_gold"].to_numpy(dtype=float)
                for metric, values in (
                    ("Recall@1", (scores <= 1).astype(float)),
                    ("Recall@5", (scores <= 5).astype(float)),
                    ("MRR", 1.0 / scores),
                ):
                    mean, low, high = bootstrap_ci(values, n=args.n_boot, seed=args.seed)
                    results_log.append_result(
                        {
                            "system": f"{system}-{tag}",
                            "task": "t3_xquad",
                            "setting": "hi-en",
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
            rows.append(
                {
                    "system": system,
                    "method": method,
                    "pooled_recall1": recall1(pooled),
                    "oracle_recall1": recall1(oracle_ranks),
                    "chosen": json.dumps(chosen),
                }
            )
            print(f"  {method}: pooled R@1={recall1(pooled):.4f}  chosen={chosen}")

    if fold_audit:
        pd.concat(fold_audit, ignore_index=True).to_csv(args.output_dir / "x24_fusion_grid.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "x24_fusion.csv", index=False)
    print(f"\nwrote {args.output_dir / 'x24_fusion.csv'}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return 0


def _query_ids() -> list[str]:
    data, _pools = _load_xquad()
    return [question.qid for question in data.questions]


def _gold_pids() -> list[list[str]]:
    data, pools = _load_xquad()
    pool = xquad.build_pool(data, setting="hi-en", pools=pools)
    return [[pool.candidate_ids[index] for index in gold] for gold in pool.gold_indices]


if __name__ == "__main__":
    sys.exit(main())
