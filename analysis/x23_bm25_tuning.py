"""X2.3: tune BM25 ``k1``/``b`` and a Hindi stopword list by cross-fitting.

Selecting ``k1``/``b`` on the same queries that are then reported would be
tuning on the evaluation set, so this uses the checklist's **cross-fit**: split
the queries into two folds by a seeded permutation, choose the best configuration
on fold A and score fold B with it, then swap and pool.  Every query is scored by
parameters that never saw it, and the pooled per-item file is what gets logged.

The pool of paragraphs is never split — only the queries.  Splitting candidates
would change the retrieval task itself.

Usage::

    uv run python analysis/x23_bm25_tuning.py                 # T3 en-en, hi-hi and T3b hi-hi
    uv run python analysis/x23_bm25_tuning.py --task t3_xquad --settings en-en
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

from src import rankers, results_log  # noqa: E402
from src.metrics import bootstrap_ci  # noqa: E402
from src.tasks import miracl, xquad  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"

# The first pass chose b=0.5 in every fold, i.e. the grid edge, so the grid is
# extended downwards before any result is believed.
K1_GRID = (0.9, 1.2, 1.5, 2.0)
B_GRID = (0.25, 0.35, 0.5, 0.65, 0.75, 0.9)

# Hindi function words only.  Kept deliberately short: every entry is a decision
# that removes evidence, and long lists are where BM25 tuning goes wrong.
STOPWORDS_HI = (
    "का", "की", "के", "को", "में", "से", "और", "है", "हैं", "था", "थी", "थे",
    "हो", "हुआ", "हुई", "हुए", "कि", "पर", "यह", "वह", "ये", "वे", "एक", "भी",
)
STOPWORD_OPTIONS: tuple[tuple[str, ...], ...] = ((), STOPWORDS_HI)


def settings_key(k1: float, b: float, stopwords: tuple[str, ...]) -> str:
    """Return a short, stable label for one configuration."""
    return f"k1={k1},b={b},stop={'none' if not stopwords else str(len(stopwords))}"


def fold_assignment(n_items: int, *, folds: int, seed: int) -> np.ndarray:
    """Return a seeded fold id per query, balanced to within one item."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_items)
    assignment = np.empty(n_items, dtype=np.int64)
    assignment[order] = np.arange(n_items) % folds
    return assignment


def recall1(ranks: np.ndarray) -> float:
    """Return Recall@1 for a rank vector."""
    return float(np.mean(ranks <= 1))


def cross_fit(
    corpus: rankers.BM25Corpus,
    queries: list[str],
    gold_indices: list[list[int]],
    *,
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Cross-fit the grid and return ``(pooled ranks, per-config table, fold ids)``.

    Returns:
        pooled:  one row per query with the rank given by the parameters chosen on
            the *other* fold, plus the configuration that produced it.
        table:   every configuration scored on every fold, for the audit trail.
        fold_of: the fold id of each query.
    """
    fold_of = fold_assignment(len(queries), folds=folds, seed=seed)
    pooled_ranks = np.empty(len(queries), dtype=np.int64)
    pooled_key: list[str] = [""] * len(queries)
    audit: list[dict] = []

    grid = list(itertools.product(K1_GRID, B_GRID, STOPWORD_OPTIONS))
    # Score every configuration once on the whole query set.  Ranks per query do
    # not depend on the fold split, so scoring per configuration once and then
    # slicing by fold is identical to refitting inside the loop and much cheaper.
    ranks_of: dict[str, np.ndarray] = {}
    for k1, b, stopwords in grid:
        key = settings_key(k1, b, stopwords)
        matrix = corpus.scores(queries, k1=k1, b=b, stopwords=set(stopwords))
        result = rankers.rank_from_scores(matrix, gold_indices)
        ranks_of[key] = result.ranks
        for fold in range(folds):
            mask = fold_of == fold
            audit.append(
                {
                    "config": key,
                    "k1": k1,
                    "b": b,
                    "stopwords": len(stopwords),
                    "fold": fold,
                    "n_queries": int(mask.sum()),
                    "recall1": recall1(result.ranks[mask]),
                }
            )
        del matrix

    for fold in range(folds):
        held_out = fold_of == fold
        training = ~held_out
        # Choose on the training folds only.
        best_key = max(
            ranks_of,
            key=lambda key: recall1(ranks_of[key][training]),
        )
        pooled_ranks[held_out] = ranks_of[best_key][held_out]
        for index in np.flatnonzero(held_out):
            pooled_key[index] = best_key

    pooled = pd.DataFrame(
        {
            "query_index": np.arange(len(queries)),
            "fold": fold_of,
            "config": pooled_key,
            "rank_of_best_gold": pooled_ranks,
        }
    )
    return pooled, pd.DataFrame(audit), fold_of


def length_diagnostic(setting: str = "en-en") -> pd.DataFrame:
    """Recall@1 by gold-paragraph length bucket for a range of ``b`` (X2.3).

    This is the check that decides whether a tuned ``b`` is a relevance gain or a
    length shortcut.  D33 says gold paragraphs are longer than distractors, so a
    lower ``b`` (weaker length normalisation) can win by rewarding length.  If the
    tuned ``b`` only wins in the longest buckets and loses in the shortest ones,
    the gain is an artefact.
    """
    data, pools = _xquad_pools()
    pool = xquad.build_pool(data, setting=setting, pools=pools)
    doc_lang = setting.split("-")[1]
    paragraphs = xquad.read_pool(PROCESSED / f"t3_pool_{doc_lang}.jsonl")
    lengths = {paragraph.pid: len(paragraph.text.split()) for paragraph in paragraphs}
    gold_length = np.array([lengths[pool.candidate_ids[g[0]]] for g in pool.gold_indices])

    corpus = rankers.BM25Corpus.build(pool.candidate_texts, lang=doc_lang)
    buckets = ((25, 75), (75, 125), (125, 175), (175, 250), (250, 10**9))
    rows = []
    for b in (0.0, 0.25, 0.35, 0.5, 0.75, 0.9):
        ranks = rankers.rank_from_scores(
            corpus.scores(pool.query_texts, k1=1.2, b=b), pool.gold_indices
        ).ranks
        row = {"setting": setting, "b": b, "overall": recall1(ranks)}
        for low, high in buckets:
            mask = (gold_length >= low) & (gold_length < high)
            row[f"[{low},{high})"] = recall1(ranks[mask]) if mask.any() else float("nan")
            row[f"n[{low},{high})"] = int(mask.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Cross-fit BM25 on the requested tasks and log the pooled rows."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", default=["t3_xquad", "t3b_miracl"])
    parser.add_argument("--settings", nargs="+", default=["en-en", "hi-hi"])
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument(
        "--length-diagnostic-only",
        action="store_true",
        help="skip the grid and only run the length-versus-b diagnostic (X2.3)",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.length_diagnostic_only:
        setting = args.settings[0] if args.settings else "en-en"
        diagnostic = length_diagnostic(setting)
        path = args.output_dir / f"x23_length_diagnostic_{setting.replace('-', '_')}.csv"
        diagnostic.to_csv(path, index=False)
        print(diagnostic.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
        print(f"wrote {path}")
        return 0

    rows: list[dict] = []
    audit_frames: list[pd.DataFrame] = []

    for task in args.task:
        if task == "t3b_miracl":
            pool = _miracl_pool()
            items = [("hi-hi", pool.query_texts, pool.passage_texts, pool.gold_indices, pool.query_ids)]
        else:
            data, pools = _xquad_pools()
            items = []
            for setting in args.settings:
                built = xquad.build_pool(data, setting=setting, pools=pools)
                if built.query_lang != built.doc_lang:
                    raise SystemExit(f"{task}/{setting} is cross-lingual; BM25 here is monolingual only")
                items.append(
                    (setting, built.query_texts, built.candidate_texts, built.gold_indices, built.query_ids)
                )

        for setting, queries, candidates, gold, query_ids in items:
            started = time.perf_counter()
            doc_lang = setting.split("-")[1]
            corpus = rankers.BM25Corpus.build(candidates, lang=doc_lang)
            pooled, audit, _ = cross_fit(corpus, queries, gold, folds=args.folds, seed=args.seed)
            audit = audit.assign(task=task, setting=setting)
            audit_frames.append(audit)

            frame = pd.DataFrame(
                {
                    "query_id": query_ids,
                    "gold_ids": _gold_pids(task, setting, gold),
                    "rank_of_best_gold": pooled["rank_of_best_gold"].to_numpy(),
                    "top1": pooled["rank_of_best_gold"].to_numpy() <= 1,
                    "top5": pooled["rank_of_best_gold"].to_numpy() <= 5,
                    "rr": 1.0 / pooled["rank_of_best_gold"].to_numpy(),
                    "n_candidates": len(candidates),
                }
            )
            chosen = pooled["config"].value_counts()
            note = (
                f"tuned=crossfit folds={args.folds} seed={args.seed} "
                f"chosen={'|'.join(f'{key}({count})' for key, count in chosen.items())} "
                f"grid={len(K1_GRID) * len(B_GRID) * len(STOPWORD_OPTIONS)} configs"
            )
            if not args.no_log:
                path = results_log.write_per_item(
                    task, "bm25-tuned", setting, frame, results_dir=args.results_dir
                )
                print(f"wrote {path}")
                ranks = frame["rank_of_best_gold"].to_numpy(dtype=float)
                metrics = {"Recall@1": (ranks <= 1).astype(float), "Recall@5": (ranks <= 5).astype(float), "MRR": 1.0 / ranks}
                for metric, scores in metrics.items():
                    mean, low, high = bootstrap_ci(scores, n=args.n_boot, seed=args.seed)
                    results_log.append_result(
                        {
                            "system": "bm25-tuned",
                            "task": task,
                            "setting": setting,
                            "metric": metric,
                            "value": mean,
                            "ci_low": low,
                            "ci_high": high,
                            "n_items": len(scores),
                            "runtime_s": round(time.perf_counter() - started, 1),
                            "notes": note,
                        },
                        results_dir=args.results_dir,
                    )

            baseline = _frozen_baseline(task, setting)
            print(
                f"{task}/{setting}: pooled Recall@1={recall1(frame['rank_of_best_gold'].to_numpy()) :.4f}"
                + (f"  (frozen bm25 {baseline:.4f})" if baseline is not None else "")
                + f"  chosen={dict(chosen)}  [{time.perf_counter() - started:.0f}s]"
            )
            rows.append(
                {
                    "task": task,
                    "setting": setting,
                    "pooled_recall1": recall1(frame["rank_of_best_gold"].to_numpy()),
                    "frozen_recall1": baseline,
                    "vote": json.dumps({key: int(count) for key, count in chosen.items()}),
                }
            )

    if audit_frames:
        pd.concat(audit_frames, ignore_index=True).to_csv(
            args.output_dir / "x23_bm25_grid.csv", index=False
        )
        print(f"wrote {args.output_dir / 'x23_bm25_grid.csv'}")
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output_dir / "x23_bm25_tuning.csv", index=False)
    print(f"wrote {args.output_dir / 'x23_bm25_tuning.csv'}")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return 0


def _frozen_baseline(task: str, setting: str) -> float | None:
    """Return the frozen ``bm25`` Recall@1 for the same task and setting."""
    path = REPO_ROOT / "results" / "results.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    match = frame[
        (frame.system == "bm25")
        & (frame.task == task)
        & (frame.setting == setting)
        & (frame.metric == "Recall@1")
    ]
    return float(match["value"].iloc[-1]) if len(match) else None


def _xquad_pools():
    """Load the XQuAD tables and pools the same way ``run_eval`` does."""
    return xquad.load_xquad(
        REPO_ROOT / "data" / "raw" / "xquad", expected_questions=1190, expected_paragraphs=240
    ), xquad.load_pools(PROCESSED)


def _miracl_pool() -> miracl.MiraclPool:
    """Load the cached MIRACL pool (run a T3b evaluation first)."""
    cache = REPO_ROOT / "data" / "vectors" / "miracl_pool.jsonl"
    if not cache.exists():
        raise SystemExit(f"{cache} is missing; run a t3b_miracl evaluation first")
    payload = json.loads(cache.read_text(encoding="utf-8"))
    meta = payload["meta"]
    return miracl.MiraclPool(
        query_ids=payload["query_ids"],
        query_texts=payload["query_texts"],
        passage_ids=payload["passage_ids"],
        passage_texts=payload["passage_texts"],
        gold_indices=payload["gold_indices"],
        n_relevant_passages=int(meta["n_relevant_passages"]),
        n_random_passages=int(meta["n_random_passages"]),
        corpus_size=int(meta["corpus_size"]),
    )


def _gold_pids(task: str, setting: str, gold_indices: list[list[int]]) -> list[list[str]]:
    """Return the candidate ids of each query's gold items.

    T3 pool paragraphs carry pids in the pool file; T3b passages carry their
    MIRACL ids.  Both are recovered by position from the pool the caller built.
    """
    if task == "t3b_miracl":
        pool = _miracl_pool()
        return [[pool.passage_ids[index] for index in golds] for golds in gold_indices]
    paragraphs = xquad.read_pool(PROCESSED / f"t3_pool_{setting.split('-')[1]}.jsonl")
    return [[paragraphs[index].pid for index in golds] for golds in gold_indices]


if __name__ == "__main__":
    sys.exit(main())
