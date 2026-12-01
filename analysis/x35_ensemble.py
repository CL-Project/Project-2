"""X3.5: does averaging w2v and ft into one static system help on T1?

Two static models against one pretrained system is the framing the checklist
asks for, and it must be labelled that way in the report: an ensemble is a
*model class*, not extra data.

Method, on the T1 bilingual-lexicon task:

1. Map both systems into English space with their own Procrustes fits.
2. Compute a CSLS similarity matrix per system over the shared candidate pool.
3. Score ``w * s_w2v + (1 - w) * s_ft`` for ``w`` on a grid.
4. Select ``w`` on cross-validation folds 1-4 and report fold 5, exactly as X3.1
   and X3.3 do, so the ensemble weight is never chosen on data it is scored on.

A single CSLS pass costs one hubness term per system; fitting both maps per fold
is the larger cost, so the two matrices are computed per fold and reused across
the weight grid rather than recomputed.

Usage::

    uv run python analysis/x35_ensemble.py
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
from src.embeddings import align, static  # noqa: E402
from src.metrics import bootstrap_ci  # noqa: E402
from src.retrieval import hubness_mean, score_matrix  # noqa: E402
from src.tasks import bli  # noqa: E402

MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SETTING = "hi-en"
FOLDS = 5
SELECTION_FOLDS = (0, 1, 2, 3)
HELDOUT_FOLD = 4
WEIGHT_GRID = np.round(np.arange(0.0, 1.01, 0.1), 2)
CSLS_K = 10


def load_candidates(lang: str) -> list[str]:
    """Load the frozen shared candidate vocabulary."""
    return [
        line.rstrip("\n")
        for line in (PROCESSED / f"candidates_{lang}.txt").open(encoding="utf-8")
        if line.strip()
    ]


def csls_scores(
    query_vectors: np.ndarray,
    source_matrix: np.ndarray,
    candidate_matrix: np.ndarray,
) -> np.ndarray:
    """Return the CSLS-corrected ``(n_queries, n_candidates)`` score block."""
    hubness = hubness_mean(source_matrix, candidate_matrix, CSLS_K)
    similarity = score_matrix(query_vectors, candidate_matrix)
    return similarity - hubness[None, :]


def rank_from_block(block: np.ndarray, golds: list[list[int]]) -> np.ndarray:
    """Return the 1-based rank of the best gold for each row of ``block``."""
    ranks = np.empty(block.shape[0], dtype=np.int64)
    for index, gold_ids in enumerate(golds):
        row = block[index]
        best = min(int(np.sum(row > row[gold])) + 1 for gold in gold_ids)
        ranks[index] = best
    return ranks


def main(argv: list[str] | None = None) -> int:
    """Run the w2v + ft ensemble sweep with cross-validated weight selection."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--static-root", type=Path, default=None, help="shared root for both systems")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    root = static.STATIC_ROOT if args.static_root is None else args.static_root
    vectors = {
        system: (static.load(system, "hi", static_root=root),
                 static.load(system, "en", static_root=root))
        for system in ("w2v", "ft")
    }

    source_candidates = load_candidates("hi")
    target_candidates = load_candidates("en")
    pairs = align.read_pairs(MUSE_DIR / f"{SETTING}.0-5000.txt")
    dictionary = bli.read_dictionary(MUSE_DIR / f"{SETTING}.0-5000.txt")
    pool = bli.build_pool(
        dictionary, setting=SETTING,
        source_candidates=source_candidates, target_candidates=target_candidates,
    )
    fold_of = bli.fold_assignment(sorted(dictionary), folds=FOLDS, seed=args.seed)
    fold_indices = {
        fold: [index for index, word in enumerate(pool.query_words) if fold_of.get(word) == fold]
        for fold in range(FOLDS)
    }

    # One fold at a time, keeping only per-query ranks for each weight.  Holding
    # every fold's score block would need ~6.5 GB on this 14 GB laptop (5 folds x
    # 2 systems x 1458 x 112703 floats) and that is what exhausted memory once.
    rows: list[dict] = []
    selection_ranks: dict[float, list[np.ndarray]] = {float(w): [] for w in WEIGHT_GRID}
    heldout_ranks: dict[float, np.ndarray] = {}
    started = time.perf_counter()
    for fold in range(FOLDS):
        members = fold_indices[fold]
        if not members:
            continue
        fold_pairs = [pair for pair in pairs if fold_of.get(pair[0]) != fold]
        golds = [pool.gold_indices[i] for i in members]
        query_words = [pool.query_words[i] for i in members]

        per_system: dict[str, np.ndarray] = {}
        for system in ("w2v", "ft"):
            source_vectors, target_vectors = vectors[system]
            mapping, _ = align.fit_mapping(source_vectors, target_vectors, fold_pairs)
            source_matrix = align.apply_mapping(
                static.vector_matrix(source_vectors, source_candidates), mapping
            )
            queries = align.apply_mapping(
                static.vector_matrix(source_vectors, query_words), mapping
            )
            candidate_matrix = static.vector_matrix(target_vectors, pool.candidate_words)
            per_system[system] = csls_scores(queries, source_matrix, candidate_matrix)
            del source_matrix, queries, candidate_matrix

        for weight in WEIGHT_GRID:
            block = float(weight) * per_system["w2v"] + (1.0 - float(weight)) * per_system["ft"]
            ranks = rank_from_block(block, golds)
            if fold == HELDOUT_FOLD:
                heldout_ranks[float(weight)] = ranks
            else:
                selection_ranks[float(weight)].append(ranks)
        del per_system
        print(f"  fold {fold}: scored ({time.perf_counter() - started:.0f}s)", flush=True)

    for weight in WEIGHT_GRID:
        ranks = np.concatenate(selection_ranks[float(weight)])
        rows.append(
            {
                "w2v_weight": float(weight),
                "selection_p1": float(np.mean(ranks <= 1)),
                "selection_mrr": float(np.mean(1.0 / ranks)),
                "heldout_p1": float(np.mean(heldout_ranks[float(weight)] <= 1)),
                "heldout_mrr": float(np.mean(1.0 / heldout_ranks[float(weight)])),
                "n_selection": int(ranks.size),
                "n_heldout": int(heldout_ranks[float(weight)].size),
            }
        )
        print(
            f"  w2v weight {weight:.1f}: selection P@1={rows[-1]['selection_p1']:.4f} "
            f"MRR={rows[-1]['selection_mrr']:.4f} | heldout P@1={rows[-1]['heldout_p1']:.4f}",
            flush=True,
        )

    table = pd.DataFrame(rows)
    path = args.output_dir / "x35_ensemble.csv"
    table.to_csv(path, index=False)
    print(f"\nwrote {path}")

    # Selection on folds 1-4 only; fold 5 is untouched until reported.
    chosen = table.sort_values("selection_mrr", ascending=False).iloc[0]
    print(
        f"selected weight on CV folds 1-4: w2v={chosen.w2v_weight:.1f} "
        f"(selection P@1 {chosen.selection_p1:.4f}, heldout {chosen.heldout_p1:.4f})"
    )
    for label, weight in (("w2v alone", 1.0), ("ft alone", 0.0)):
        row = table[table.w2v_weight == weight].iloc[0]
        print(f"{label}: selection P@1 {row.selection_p1:.4f}, heldout {row.heldout_p1:.4f}")

    chosen_weight = float(chosen.w2v_weight)
    heldout = heldout_ranks[chosen_weight]
    _, low, high = bootstrap_ci((heldout <= 1).astype(float))
    summary = {
        "selected_on": "selection_mrr (CV folds 1-4; fold 5 held out)",
        "selected_w2v_weight": float(chosen.w2v_weight),
        "heldout_p1": float(chosen.heldout_p1),
        "heldout_ci": [float(low), float(high)],
        "label": "ensemble of two static models; not comparable to a single pretrained system",
    }
    (args.output_dir / "x35_ensemble_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_log:
        results_log.append_result(
            {
                "system": "w2v+ft-ens",
                "task": "t1_bli",
                "setting": f"{SETTING}_ens",
                "metric": "P@1",
                # The logged value is the HELD-OUT fold, never the selection
                # number: the weight was chosen on folds 1-4, so reporting that
                # same score would be the leak X3.1 warns about.
                "value": float(chosen.heldout_p1),
                "ci_low": float(low),
                "ci_high": float(high),
                "n_items": int(chosen.n_heldout),
                "notes": (
                    f"w2v_weight={chosen.w2v_weight:.1f} selected on CV folds 1-4; "
                    f"value is the held-out fold 5; "
                    f"selection_p1={chosen.selection_p1:.4f}; two static models, one system"
                ),
            },
            results_dir=args.results_dir,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
