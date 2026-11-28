"""X1.5: decompose the ``ft_ref`` advantage into data, training and alignment.

The report's Section 6 attributes the gap between ``ft_ref`` (released aligned
fastText wiki vectors) and our ``ft`` (fastText we trained on 37M Wikipedia
tokens, ours aligned with Procrustes) to corpus size.  That is not established:
``ft_ref`` differs in data, in training setup *and* in alignment method (the
released vectors are aligned with RCSLS, ours with Procrustes).

The unaligned released wiki vectors have the same data and training as
``ft_ref`` but no released alignment, so fitting **our** Procrustes on them
isolates each factor:

    raw-wiki + Procrustes   vs  our ft        -> data and training setup
    raw-wiki + Procrustes   vs  ft_ref        -> the alignment method

All three are scored on the frozen T1 ``hi-en`` common query set with the frozen
candidate pools and CSLS(10), so the comparison is like for like.

It also runs a leakage diagnostic on ``ft_ref``: if the released alignment was
fitted on the MUSE train dictionary, those pairs must score far better than the
held-out test pairs.  The checklist says this could not be confirmed from the
fastText page, so it is measured instead of assumed.

Usage::

    uv run python analysis/x15_decompose_ft_ref.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.embeddings import align, static  # noqa: E402
from src.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from src.retrieval import hubness_mean  # noqa: E402
from src.tasks import bli  # noqa: E402

MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
FASTTEXT_DIR = REPO_ROOT / "data" / "raw" / "fasttext"
PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SETTING = "hi-en"


def load_candidates(lang: str) -> list[str]:
    """Load the frozen shared candidate vocabulary."""
    path = PROCESSED / f"candidates_{lang}.txt"
    return [line.rstrip("\n") for line in path.open("r", encoding="utf-8") if line.strip()]


def load_unaligned(lang: str, *, limit: int) -> object:
    """Load the unaligned released wiki vectors (head of the file only)."""
    return static.load_pretrained(FASTTEXT_DIR / f"wiki.{lang}.vec", limit=limit)


def score_pool(
    query: np.ndarray, candidates: np.ndarray, source: np.ndarray, gold: list[list[int]], *, csls_k: int
) -> np.ndarray:
    """Return the per-query rank of the best gold candidate under CSLS."""
    hubness = hubness_mean(source, candidates, csls_k)
    result = bli.rank_csls(query, candidates, gold, source=source, csls_k=csls_k, hubness=hubness)
    return result.ranks


def seed_accuracy(vectors_hi, vectors_en, pairs: list[tuple[str, str]]) -> tuple[float, int]:
    """Return top-1 accuracy and the number of usable pairs on a seed dictionary."""
    usable = [(hi, en) for hi, en in pairs if hi in vectors_hi and en in vectors_en]
    if not usable:
        return float("nan"), 0
    source = align.l2_normalize(np.vstack([np.asarray(vectors_hi[hi]) for hi, _ in usable]).astype(np.float32))
    target = align.l2_normalize(np.vstack([np.asarray(vectors_en[en]) for _, en in usable]).astype(np.float32))
    hits = 0
    # Chunked to keep memory flat; 2,000 x 2,000 is small but this is shared code.
    for start in range(0, len(usable), 512):
        block = source[start : start + 512] @ target.T
        hits += int(np.sum(np.argmax(block, axis=1) == np.arange(start, min(start + 512, len(usable)))))
    return hits / len(usable), len(usable)


def main(argv: list[str] | None = None) -> int:
    """Score the three systems on T1 hi-en and write the decomposition table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=200_000, help="vectors to load from each file")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = static.load_models_config()
    csls_k = int(models["alignment"]["csls_k"])
    source_lang, target_lang = bli.parse_setting(SETTING)
    source_candidates = load_candidates(source_lang)
    target_candidates = load_candidates(target_lang)

    dictionary = bli.read_dictionary(MUSE_DIR / f"{SETTING}.5000-6500.txt")
    pool = bli.build_pool(
        dictionary,
        setting=SETTING,
        source_candidates=source_candidates,
        target_candidates=target_candidates,
    )
    print(f"T1 common set: {pool.n_queries} queries, {pool.n_excluded} excluded, {pool.n_candidates} candidates")

    train_pairs = align.read_pairs(MUSE_DIR / f"{SETTING}.0-5000.txt")
    test_pairs = align.read_pairs(MUSE_DIR / f"{SETTING}.5000-6500.txt")

    # --- our ft ---
    ft_hi, ft_en = static.load("ft", "hi"), static.load("ft", "en")
    ft_mapping, ft_used = align.fit_mapping(ft_hi, ft_en, train_pairs)
    ft_query = align.apply_mapping(static.vector_matrix(ft_hi, pool.query_words), ft_mapping)
    ft_source = align.apply_mapping(static.vector_matrix(ft_hi, source_candidates), ft_mapping)
    ft_cand = align.l2_normalize(static.vector_matrix(ft_en, pool.candidate_words))
    ft_ranks = score_pool(ft_query, ft_cand, ft_source, pool.gold_indices, csls_k=csls_k)
    print(f"ft            : P@1={np.mean(ft_ranks <= 1):.4f} (mapping on {ft_used} pairs)")

    # --- released aligned vectors (ft_ref) ---
    ref_hi, ref_en = load_unaligned("hi", limit=args.limit), load_unaligned("en", limit=args.limit)
    aligned_hi = static.load_pretrained(FASTTEXT_DIR / "wiki.hi.align.vec", limit=args.limit)
    aligned_en = static.load_pretrained(FASTTEXT_DIR / "wiki.en.align.vec", limit=args.limit)
    ref_query = align.l2_normalize(static.vector_matrix(aligned_hi, pool.query_words))
    ref_source = align.l2_normalize(static.vector_matrix(aligned_hi, source_candidates))
    ref_cand = align.l2_normalize(static.vector_matrix(aligned_en, pool.candidate_words))
    ref_ranks = score_pool(ref_query, ref_cand, ref_source, pool.gold_indices, csls_k=csls_k)
    print(f"ft_ref        : P@1={np.mean(ref_ranks <= 1):.4f} (released alignment)")

    # --- unaligned released vectors + our Procrustes ---
    raw_mapping, raw_used = align.fit_mapping(ref_hi, ref_en, train_pairs)
    raw_query = align.apply_mapping(static.vector_matrix(ref_hi, pool.query_words), raw_mapping)
    raw_source = align.apply_mapping(static.vector_matrix(ref_hi, source_candidates), raw_mapping)
    raw_cand = align.l2_normalize(static.vector_matrix(ref_en, pool.candidate_words))
    raw_ranks = score_pool(raw_query, raw_cand, raw_source, pool.gold_indices, csls_k=csls_k)
    print(f"raw-wiki+Proc : P@1={np.mean(raw_ranks <= 1):.4f} (mapping on {raw_used} pairs)")

    # --- table with paired intervals ---
    rows = []
    for name, ranks in (("ft", ft_ranks), ("raw_wiki_procrustes", raw_ranks), ("ft_ref", ref_ranks)):
        score = (ranks <= 1).astype(float)
        value, low, high = bootstrap_ci(score, n=args.n_boot, seed=args.seed)
        rows.append({"system": name, "metric": "P@1", "value": value, "ci_low": low, "ci_high": high,
                     "n_items": len(score), "n_candidates": pool.n_candidates})
    comparisons = [
        ("raw_wiki_procrustes", "ft", "data_and_training"),
        ("raw_wiki_procrustes", "ft_ref", "alignment_method"),
        ("ft_ref", "ft", "total_gap"),
    ]
    score_of = {
        "ft": (ft_ranks <= 1).astype(float),
        "raw_wiki_procrustes": (raw_ranks <= 1).astype(float),
        "ft_ref": (ref_ranks <= 1).astype(float),
    }
    for left, right, label in comparisons:
        diff, low, high, _ = paired_bootstrap_diff(score_of[left], score_of[right], n=args.n_boot, seed=args.seed)
        rows.append(
            {
                "system": f"diff:{left}-{right}",
                "metric": label,
                "value": diff,
                "ci_low": low,
                "ci_high": high,
                "n_items": len(score_of[left]),
                "n_candidates": pool.n_candidates,
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "x15_ft_ref_decomposition.csv", index=False)
    print("\n" + table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    # --- leakage diagnostic: MUSE train pairs vs held-out test pairs ---
    diagnostics = {}
    for name, vectors_hi, vectors_en in (
        ("ft_ref", aligned_hi, aligned_en),
        ("raw_wiki", ref_hi, ref_en),
        ("ft", ft_hi, ft_en),
    ):
        train_acc, n_train = seed_accuracy(vectors_hi, vectors_en, train_pairs)
        test_acc, n_test = seed_accuracy(vectors_hi, vectors_en, test_pairs)
        diagnostics[name] = {
            "muse_train_top1": round(train_acc, 4),
            "n_train_pairs": n_train,
            "muse_test_top1": round(test_acc, 4),
            "n_test_pairs": n_test,
            "train_minus_test": round(train_acc - test_acc, 4),
        }
    path = args.output_dir / "x15_seed_leakage.json"
    path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print("\nseed-dictionary diagnostic (no mapping applied, raw 300-d cosine):")
    print(json.dumps(diagnostics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
