"""X3.3: does a better mapping help the static systems on T1?

Three changes are tried in the order the checklist gives, each on top of the last:

1. **Clean the seed dictionary.**  22.8% of the `hi-en` MUSE train pairs are
   one-to-one; the rest share a source or a target, and shared targets are
   function words ("own", "your", "mostly") that pull the orthogonal fit.
2. **Centre before fitting** (normalise, centre, normalise).
3. **Iterative refinement**: induce a dictionary from mutual nearest neighbours
   on the shared candidate pools and refit, twice.
4. **CSLS k** in {5, 10, 20} is swept at the end on top of the best mapping.

Everything is selected on the **MUSE-train cross-validation** (folds 1-4), never
on test pairs, FLORES, XQuAD or MIRACL (D10, D42).  Fold 5 is held out and
reported but never used to choose, so H2a can use it honestly (X3.1's rule).

Retrieval cost is the hubness term, which is 7 s per fold on the GPU after the
X3.1 fix; five folds per configuration puts a whole mapping variant at about a
minute.

Usage::

    uv run python analysis/x33_better_mapping.py --system ft
    uv run python analysis/x33_better_mapping.py --system w2v --static-root ~/x31-.../final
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

from src import results_log  # noqa: E402
from src.embeddings import align, static  # noqa: E402
from src.retrieval import hubness_mean  # noqa: E402
from src.tasks import bli  # noqa: E402

MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SETTING = "hi-en"
FOLDS = 5
SELECTION_FOLDS = (0, 1, 2, 3)
HELDOUT_FOLD = 4

VARIANTS = (
    {"name": "frozen", "clean": "none", "centred": False, "refine": 0},
    {"name": "clean", "clean": "one_to_one", "centred": False, "refine": 0},
    {"name": "clean_drop_target", "clean": "drop_shared_target", "centred": False, "refine": 0},
    {"name": "centred", "clean": "none", "centred": True, "refine": 0},
    {"name": "clean_centred", "clean": "one_to_one", "centred": True, "refine": 0},
    {"name": "refined", "clean": "none", "centred": False, "refine": 2},
    {"name": "clean_centred_refined", "clean": "one_to_one", "centred": True, "refine": 2},
)
CSLS_K_GRID = (5, 10, 20)


def load_candidates(lang: str) -> list[str]:
    """Load the frozen shared candidate vocabulary."""
    path = PROCESSED / f"candidates_{lang}.txt"
    return [line.rstrip("\n") for line in path.open("r", encoding="utf-8") if line.strip()]


def build_mapping(
    variant: dict,
    *,
    source_vectors,
    target_vectors,
    pairs: list[tuple[str, str]],
    source_candidates: list[str],
    target_candidates: list[str],
) -> tuple[np.ndarray, dict]:
    """Fit one mapping variant and return ``(mapping, audit info)``."""
    cleaned = align.clean_dictionary(pairs, strategy=variant["clean"])
    usable = [
        (source, target)
        for source, target in cleaned
        if source in source_vectors and target in target_vectors
    ]
    if len(usable) < 2:
        raise SystemExit(f"{variant['name']}: only {len(usable)} usable pairs after cleaning")

    source_matrix = np.vstack([source_vectors[word] for word, _ in usable])
    target_matrix = np.vstack([target_vectors[word] for _, word in usable])
    if variant["centred"]:
        mapping = align.procrustes_centred(source_matrix, target_matrix)
    else:
        mapping = align.procrustes(source_matrix, target_matrix)

    history: list[float] = []
    if variant["refine"]:
        mapping, history = align.refine_mapping(
            source_vectors,
            target_vectors,
            usable,
            mapping,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
            iterations=variant["refine"],
        )
    if not align.is_orthogonal(mapping):
        raise RuntimeError(f"{variant['name']}: mapping is not orthogonal")
    return mapping, {"n_pairs": len(usable), "refine_history": history}


def cv_ranks(
    *,
    variant: dict,
    source_vectors,
    target_vectors,
    pairs: list[tuple[str, str]],
    source_candidates: list[str],
    target_candidates: list[str],
    pool: bli.BLIPool,
    dictionary: dict,
    fold_of: dict[str, int],
    csls_k: int,
) -> dict[str, np.ndarray]:
    """Cross-validate one mapping configuration, refitting per fold."""
    candidates = align.l2_normalize(static.vector_matrix(target_vectors, pool.candidate_words))
    ranks = np.empty(pool.n_queries, dtype=np.int64)
    fold_indices = {
        fold: [index for index, word in enumerate(pool.query_words) if fold_of.get(word) == fold]
        for fold in range(FOLDS)
    }

    for fold in range(FOLDS):
        members = fold_indices[fold]
        if not members:
            continue
        # Refit on the training folds only, so the held-out fold never influences
        # the map that scores it.
        fold_pairs = [pair for pair in pairs if fold_of.get(pair[0]) != fold]
        fold_mapping, _ = build_mapping(
            variant,
            source_vectors=source_vectors,
            target_vectors=target_vectors,
            pairs=fold_pairs,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
        )
        source_matrix = align.apply_mapping(static.vector_matrix(source_vectors, source_candidates), fold_mapping)
        queries = align.apply_mapping(
            static.vector_matrix(source_vectors, [pool.query_words[index] for index in members]), fold_mapping
        )
        golds = [pool.gold_indices[index] for index in members]
        hubness = hubness_mean(source_matrix, candidates, csls_k)
        ranks[members] = bli.rank_csls(
            queries, candidates, golds, source=source_matrix, csls_k=csls_k, hubness=hubness
        ).ranks

    selection = np.concatenate([ranks[fold_indices[fold]] for fold in SELECTION_FOLDS])
    heldout = ranks[fold_indices[HELDOUT_FOLD]]
    return {"all": ranks, "selection": selection, "heldout": heldout}


def main(argv: list[str] | None = None) -> int:
    """Run the mapping variants and the CSLS sweep, selecting on CV folds 1-4."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default="ft", choices=sorted(static.SYSTEMS))
    parser.add_argument("--static-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--skip-csls-sweep", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    root = static.STATIC_ROOT if args.static_root is None else args.static_root
    source_vectors = static.load(args.system, "hi", static_root=root)
    target_vectors = static.load(args.system, "en", static_root=root)
    source_candidates = load_candidates("hi")
    target_candidates = load_candidates("en")
    pairs = align.read_pairs(MUSE_DIR / f"{SETTING}.0-5000.txt")
    dictionary = bli.read_dictionary(MUSE_DIR / f"{SETTING}.0-5000.txt")
    pool = bli.build_pool(
        dictionary,
        setting=SETTING,
        source_candidates=source_candidates,
        target_candidates=target_candidates,
    )
    fold_of = bli.fold_assignment(sorted(dictionary), folds=FOLDS, seed=args.seed)

    rows: list[dict] = []
    best: tuple[str, float, dict] | None = None
    for variant in VARIANTS:
        started = time.perf_counter()
        # Report the mapping fitted on all train pairs for its size; the CV below
        # refits per fold, which is what the numbers come from.
        _, audit = build_mapping(
            variant,
            source_vectors=source_vectors,
            target_vectors=target_vectors,
            pairs=pairs,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
        )
        ranks = cv_ranks(
            variant=variant,
            source_vectors=source_vectors,
            target_vectors=target_vectors,
            pairs=pairs,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
            pool=pool,
            dictionary=dictionary,
            fold_of=fold_of,
            csls_k=10,
        )
        row = {
            "system": args.system,
            "static_root": "frozen" if args.static_root is None else str(args.static_root),
            "variant": variant["name"],
            "clean": variant["clean"],
            "centred": variant["centred"],
            "refine": variant["refine"],
            "csls_k": 10,
            "n_pairs": audit["n_pairs"],
            "refine_history": json.dumps(audit["refine_history"]),
            "selection_p1": float(np.mean(ranks["selection"] <= 1)),
            "selection_mrr": float(np.mean(1.0 / ranks["selection"])),
            "heldout_p1": float(np.mean(ranks["heldout"] <= 1)),
            "heldout_mrr": float(np.mean(1.0 / ranks["heldout"])),
            "n_selection": int(ranks["selection"].size),
            "n_heldout": int(ranks["heldout"].size),
            "runtime_s": round(time.perf_counter() - started, 1),
        }
        rows.append(row)
        print(
            f"  {variant['name']:24s} pairs={audit['n_pairs']:5d} "
            f"selection P@1={row['selection_p1']:.4f} MRR={row['selection_mrr']:.4f} | "
            f"heldout P@1={row['heldout_p1']:.4f}",
            flush=True,
        )
        if best is None or row["selection_mrr"] > best[1]:
            best = (variant["name"], row["selection_mrr"], variant)

    # CSLS k sweep on top of the selected variant.
    if not args.skip_csls_sweep and best is not None:
        for csls_k in CSLS_K_GRID:
            if csls_k == 10:
                continue
            variant = best[2]
            started = time.perf_counter()
            ranks = cv_ranks(
                variant=variant,
                source_vectors=source_vectors,
                target_vectors=target_vectors,
                pairs=pairs,
                source_candidates=source_candidates,
                target_candidates=target_candidates,
                pool=pool,
                dictionary=dictionary,
                fold_of=fold_of,
                csls_k=csls_k,
            )
            rows.append(
                {
                    "system": args.system,
                    "static_root": "frozen" if args.static_root is None else str(args.static_root),
                    "variant": variant["name"],
                    "clean": variant["clean"],
                    "centred": variant["centred"],
                    "refine": variant["refine"],
                    "csls_k": csls_k,
                    "n_pairs": np.nan,
                    "refine_history": "",
                    "selection_p1": float(np.mean(ranks["selection"] <= 1)),
                    "selection_mrr": float(np.mean(1.0 / ranks["selection"])),
                    "heldout_p1": float(np.mean(ranks["heldout"] <= 1)),
                    "heldout_mrr": float(np.mean(1.0 / ranks["heldout"])),
                    "n_selection": int(ranks["selection"].size),
                    "n_heldout": int(ranks["heldout"].size),
                    "runtime_s": round(time.perf_counter() - started, 1),
                }
            )
            print(
                f"  csls_k={csls_k:<3d} on {variant['name']:24s} "
                f"selection P@1={rows[-1]['selection_p1']:.4f} MRR={rows[-1]['selection_mrr']:.4f}",
                flush=True,
            )

    table = pd.DataFrame(rows)
    path = args.output_dir / f"x33_mapping_{args.system}.csv"
    table.to_csv(path, index=False)
    print(f"\nwrote {path}")

    chosen = table.sort_values("selection_mrr", ascending=False).iloc[0]
    print(
        f"selected on CV folds 1-4: variant={chosen.variant} csls_k={int(chosen.csls_k)} "
        f"(selection P@1 {chosen.selection_p1:.4f}, heldout P@1 {chosen.heldout_p1:.4f})"
    )
    frozen = table[(table.variant == "frozen") & (table.csls_k == 10)].iloc[0]
    print(
        f"frozen baseline: selection P@1 {frozen.selection_p1:.4f}, heldout P@1 {frozen.heldout_p1:.4f}"
    )

    summary = {
        "system": args.system,
        "selected_on": "selection_mrr (CV folds 1-4; fold 5 held out)",
        "selected": {"variant": str(chosen.variant), "csls_k": int(chosen.csls_k)},
        "frozen": {"variant": "frozen", "csls_k": 10},
        "heldout_gain": float(chosen.heldout_p1 - frozen.heldout_p1),
    }
    (args.output_dir / f"x33_mapping_summary_{args.system}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_log:
        for row in rows:
            results_log.append_result(
                {
                    "system": f"{args.system}-map",
                    "task": "t1_bli",
                    "setting": f"{SETTING}_mappingCV",
                    "metric": "P@1",
                    "value": row["selection_p1"],
                    "n_items": row["n_selection"],
                    "runtime_s": row["runtime_s"],
                    "notes": (
                        f"variant={row['variant']} clean={row['clean']} centred={row['centred']} "
                        f"refine={row['refine']} csls_k={row['csls_k']} "
                        f"selected_on=folds1-4 heldout_p1={row['heldout_p1']:.4f}"
                    ),
                },
                results_dir=args.results_dir,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
