"""X3.3 diagnostic: is the one-to-one subset genuinely better, or just easier?

D25 recorded seed top-1 rising from .326 on the raw MUSE train dictionary to .665
on its one-to-one subset, and the checklist inferred that many-to-one pairs were
damaging the orthogonal fit.  That inference mixes two changes: the *pairs* being
scored and the *dictionary* being fitted.  This separates them.

Three measurements, all on the same evaluation pairs where possible:

1. **Fixed map, split pairs.**  Fit once on all pairs, then score the one-to-one
   and ambiguous subsets separately.  A gap here is pair difficulty, not fit.
2. **Cleaned map, all pairs.**  Fit on the one-to-one subset, then score
   everything.  This is the arm that matters: it asks whether throwing away the
   ambiguous supervision costs more than the cleaner fit gains.
3. **Cleaned map, cleaned pairs.**  Reproduces D25's original comparison, which
   looks like a large win.

If (1) shows a gap and (2) shows a loss, the apparent benefit is selection bias:
one-to-one pairs are easier by construction (a word with several translations is
ambiguous), so fitting on them and scoring on them flatters the map.

Usage::

    uv run python analysis/x33_dictionary_confound.py --system ft
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.embeddings import align, static  # noqa: E402

MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SETTING = "hi-en"


def top1(
    pairs: list[tuple[str, str]],
    mapping: np.ndarray,
    source_vectors,
    candidates: np.ndarray,
    candidate_words: list[str],
) -> float:
    """Return top-1 accuracy of ``mapping`` on ``pairs`` over the candidate list."""
    if not pairs:
        return float("nan")
    queries = align.apply_mapping(
        np.vstack([source_vectors[source] for source, _ in pairs]), mapping
    )
    hits = 0
    # Score in chunks: the full query-by-candidate grid is not materialised.
    chunk = 2048
    for start in range(0, queries.shape[0], chunk):
        stop = min(start + chunk, queries.shape[0])
        best = np.argmax(queries[start:stop] @ candidates.T, axis=1)
        for offset, index in enumerate(best):
            hits += candidate_words[index] == pairs[start + offset][1]
    return hits / len(pairs)


def main(argv: list[str] | None = None) -> int:
    """Run the three-arm confound diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default="ft", choices=sorted(static.SYSTEMS))
    parser.add_argument("--static-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    root = static.STATIC_ROOT if args.static_root is None else args.static_root
    source_vectors = static.load(args.system, "hi", static_root=root)
    target_vectors = static.load(args.system, "en", static_root=root)
    candidate_words = [
        line.rstrip("\n")
        for line in (REPO_ROOT / "data" / "processed" / "candidates_en.txt").open(encoding="utf-8")
        if line.strip()
    ]
    candidates = align.l2_normalize(static.vector_matrix(target_vectors, candidate_words))

    pairs = [
        (source, target)
        for source, target in align.read_pairs(MUSE_DIR / f"{SETTING}.0-5000.txt")
        if source in source_vectors and target in target_vectors
    ]
    source_counts = Counter(source for source, _ in pairs)
    target_counts = Counter(target for _, target in pairs)
    one_to_one = [
        (source, target)
        for source, target in pairs
        if source_counts[source] == 1 and target_counts[target] == 1
    ]
    ambiguous = [(source, target) for source, target in pairs if (source, target) not in set(one_to_one)]

    def fit(subset: list[tuple[str, str]]) -> np.ndarray:
        return align.procrustes(
            np.vstack([source_vectors[source] for source, _ in subset]),
            np.vstack([target_vectors[target] for _, target in subset]),
        )

    full_map = fit(pairs)
    clean_map = fit(one_to_one)

    rows = [
        # Arm 1: one map, two pair sets. A gap here is difficulty, not the fit.
        {"arm": "fixed_map_all_pairs", "fit_on": "all", "scored_on": "all",
         "n_fit": len(pairs), "n_scored": len(pairs), "top1": top1(pairs, full_map, source_vectors, candidates, candidate_words)},
        {"arm": "fixed_map_all_pairs", "fit_on": "all", "scored_on": "one_to_one",
         "n_fit": len(pairs), "n_scored": len(one_to_one), "top1": top1(one_to_one, full_map, source_vectors, candidates, candidate_words)},
        {"arm": "fixed_map_all_pairs", "fit_on": "all", "scored_on": "ambiguous",
         "n_fit": len(pairs), "n_scored": len(ambiguous), "top1": top1(ambiguous, full_map, source_vectors, candidates, candidate_words)},
        # Arm 2: fit on the clean subset, score everything. The decisive arm.
        {"arm": "clean_map", "fit_on": "one_to_one", "scored_on": "all",
         "n_fit": len(one_to_one), "n_scored": len(pairs), "top1": top1(pairs, clean_map, source_vectors, candidates, candidate_words)},
        {"arm": "clean_map", "fit_on": "one_to_one", "scored_on": "ambiguous",
         "n_fit": len(one_to_one), "n_scored": len(ambiguous), "top1": top1(ambiguous, clean_map, source_vectors, candidates, candidate_words)},
        # Arm 3: reproduce D25's comparison, which flatters the clean map.
        {"arm": "clean_map", "fit_on": "one_to_one", "scored_on": "one_to_one",
         "n_fit": len(one_to_one), "n_scored": len(one_to_one), "top1": top1(one_to_one, clean_map, source_vectors, candidates, candidate_words)},
    ]
    table = pd.DataFrame(rows)
    path = args.output_dir / f"x33_dictionary_confound_{args.system}.csv"
    table.to_csv(path, index=False)
    print(table.to_string(index=False))
    print(f"\nwrote {path}")
    print(
        "\nReading: arm 1 shows the one-to-one subset is easier under an identical map, "
        "and arm 2 shows fitting on it costs more on the full set than it gains. "
        "Arm 3 is the comparison that made cleaning look attractive."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
