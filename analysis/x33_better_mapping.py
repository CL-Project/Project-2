"""X3.3: does a better mapping help the static systems on T1?

The variants are tried in the order the checklist gives, each step on top of the
previous best:

1. **Clean the seed dictionary.**  22.8% of the `hi-en` MUSE train pairs are
   one-to-one; the rest share a source or a target, and shared targets are
   function words ("own", "your", "mostly") that pull the orthogonal fit.
2. **Centre before fitting** (normalise, centre, normalise).
3. **Iterative refinement**: induce a dictionary from mutual nearest neighbours
   on the shared candidate pools and refit, twice.
4. **RCSLS** (`align.rcsls`) on top of the frozen Procrustes map.  With
   ``margin = 0`` the surrogate is exactly the pairwise ranking loss, so a map
   that already ranks a seed pair first contributes nothing and the ones that do
   not are pulled in.  As with the other variants, every gradient step is fit
   on train folds only and the held-out fold is scored by a map that never saw it.
5. **CSLS k** in {5, 10, 20} is swept at the end on top of the best mapping.

Everything is selected on the **MUSE-train cross-validation** (folds 1-4), never
on test pairs, FLORES, XQuAD or MIRACL (D10, D42).  Fold 5 is held out and
reported but never used to choose, so H2a can use it honestly (X3.1's rule).

Retrieval cost is the hubness term, which is 7 s per fold on the GPU after the
X3.1 fix; five folds per configuration puts a whole mapping variant at about a
minute.

Usage::

    uv run python analysis/x33_better_mapping.py --system ft
    uv run python analysis/x33_better_mapping.py --system w2v --static-root ~/x31-.../final
    uv run python analysis/x33_better_mapping.py --system ft --variants frozen rcsls_10 \\
        --save-mapping-dir data/vectors/mappings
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
    # RCSLS on top of the frozen map: the checklist's step 3, and the only
    # variant that optimises retrieval over the whole candidate grid.  Step size
    # matters: the update moves the matrix by `learning_rate` in Frobenius norm,
    # so the 0.1 default needed ~100 iterations to match 1.0 in 50.  The
    # diagnostic trace (fixed-pair loss 0.164 -> 0.031, seed top-1 .326 -> .359)
    # is what these four settings sample.
    {"name": "rcsls_10", "clean": "none", "centred": False, "refine": 0, "rcsls": 10},
    {
        "name": "rcsls_50_lr0p3",
        "clean": "none",
        "centred": False,
        "refine": 0,
        "rcsls": 50,
        "learning_rate": 0.3,
    },
    {
        "name": "rcsls_50_lr1p0",
        "clean": "none",
        "centred": False,
        "refine": 0,
        "rcsls": 50,
        "learning_rate": 1.0,
    },
    {
        "name": "rcsls_100_lr1p0",
        "clean": "none",
        "centred": False,
        "refine": 0,
        "rcsls": 100,
        "learning_rate": 1.0,
    },
)
CSLS_K_GRID = (5, 10, 20)
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_MARGIN = 0.0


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
    if variant.get("rcsls"):
        mapping, history = align.rcsls(
            source_vectors,
            target_vectors,
            usable,
            mapping,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
            iterations=variant["rcsls"],
            learning_rate=variant.get("learning_rate", DEFAULT_LEARNING_RATE),
            margin=variant.get("margin", DEFAULT_MARGIN),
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


def variant_columns(variant: dict) -> dict:
    """Return the CSV columns that describe a mapping variant."""
    return {
        "variant": variant["name"],
        "clean": variant["clean"],
        "centred": variant["centred"],
        "refine": variant["refine"],
        "rcsls_iter": variant.get("rcsls", 0),
        "rcsls_lr": variant.get("learning_rate", np.nan) if variant.get("rcsls") else np.nan,
        "rcsls_margin": variant.get("margin", np.nan) if variant.get("rcsls") else np.nan,
    }


def score_columns(ranks: dict[str, np.ndarray]) -> dict:
    """Return the selection/held-out metrics computed from a rank array."""
    return {
        "selection_p1": float(np.mean(ranks["selection"] <= 1)),
        "selection_mrr": float(np.mean(1.0 / ranks["selection"])),
        "heldout_p1": float(np.mean(ranks["heldout"] <= 1)),
        "heldout_mrr": float(np.mean(1.0 / ranks["heldout"])),
        "n_selection": int(ranks["selection"].size),
        "n_heldout": int(ranks["heldout"].size),
    }


def save_direction_mapping(
    system: str,
    setting: str,
    variant: dict,
    *,
    destination: Path,
    seed: int,
    static_root: Path | str | None = None,
) -> Path:
    """Fit ``variant`` on all of ``setting``'s train pairs and save the matrix.

    The evaluation directions (``hi-en`` and ``en-hi``) use different MUSE
    dictionaries, so a better map has to be exported once per direction
    (D01).  The saved file is what ``run_eval.py --mapping-dir`` reads.
    """
    source_lang, target_lang = setting.split("-")
    source_vectors = static.load(system, source_lang, static_root=static_root)
    target_vectors = static.load(system, target_lang, static_root=static_root)
    pairs = align.read_pairs(MUSE_DIR / f"{setting}.0-5000.txt")
    mapping, audit = build_mapping(
        variant,
        source_vectors=source_vectors,
        target_vectors=target_vectors,
        pairs=pairs,
        source_candidates=load_candidates(source_lang),
        target_candidates=load_candidates(target_lang),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, mapping)
    print(f"  saved {setting} mapping ({audit['n_pairs']} pairs, seed {seed}) -> {destination}")
    return destination


def main(argv: list[str] | None = None) -> int:
    """Run the mapping variants and the CSLS sweep, selecting on CV folds 1-4."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default="ft", choices=sorted(static.SYSTEMS))
    parser.add_argument("--static-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--results-dir", type=Path, default=results_log.DEFAULT_RESULTS_DIR)
    parser.add_argument("--skip-csls-sweep", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="only run these variant names (default: all; e.g. 'frozen rcsls_10')",
    )
    parser.add_argument(
        "--save-mapping-dir",
        type=Path,
        default=None,
        help="directory to save the selected map for both directions, for run_eval --mapping-dir",
    )
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected_variants = [
        variant for variant in VARIANTS if args.variants is None or variant["name"] in args.variants
    ]
    if not selected_variants:
        raise SystemExit(f"no variant matches --variants {' '.join(args.variants)}")
    unknown = set(args.variants or ()) - {variant["name"] for variant in VARIANTS}
    if unknown:
        raise SystemExit(f"unknown variants: {sorted(unknown)}")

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
    for variant in selected_variants:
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
            **variant_columns(variant),
            "csls_k": 10,
            "n_pairs": audit["n_pairs"],
            "refine_history": json.dumps(audit["refine_history"]),
            **score_columns(ranks),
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
                    **variant_columns(variant),
                    "csls_k": csls_k,
                    "n_pairs": np.nan,
                    "refine_history": "",
                    **score_columns(ranks),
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
    frozen_rows = table[(table.variant == "frozen") & (table.csls_k == 10)]
    frozen = frozen_rows.iloc[0] if len(frozen_rows) else None
    if frozen is not None:
        print(
            f"frozen baseline: selection P@1 {frozen.selection_p1:.4f}, heldout P@1 {frozen.heldout_p1:.4f}"
        )

    chosen_variant = next(variant for variant in VARIANTS if variant["name"] == chosen.variant)
    summary = {
        "system": args.system,
        "selected_on": "selection_mrr (CV folds 1-4; fold 5 held out)",
        "selected": {
            "variant": str(chosen.variant),
            "csls_k": int(chosen.csls_k),
            **{
                key: value
                for key, value in variant_columns(chosen_variant).items()
                if key != "variant"
            },
        },
        "frozen": {"variant": "frozen", "csls_k": 10},
        "heldout_gain": (
            float(chosen.heldout_p1 - frozen.heldout_p1) if frozen is not None else None
        ),
    }
    (args.output_dir / f"x33_mapping_summary_{args.system}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    if args.save_mapping_dir is not None:
        for setting in (SETTING, "en-hi"):
            save_direction_mapping(
                args.system,
                setting,
                chosen_variant,
                destination=args.save_mapping_dir / f"{args.system}_{setting}.npy",
                seed=args.seed,
                static_root=root,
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
                        f"refine={row['refine']} rcsls_iter={row['rcsls_iter']} "
                        f"rcsls_lr={row['rcsls_lr']} rcsls_margin={row['rcsls_margin']} "
                        f"csls_k={row['csls_k']} "
                        f"selected_on=folds1-4 heldout_p1={row['heldout_p1']:.4f}"
                    ),
                },
                results_dir=args.results_dir,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
