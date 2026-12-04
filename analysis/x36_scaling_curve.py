"""X3.6: does T1 accuracy scale with the amount of training corpus?

The report's strongest explanation for the static-versus-pretrained gap is corpus
size: our Wikipedia sample is orders of magnitude smaller than what LaBSE or mE5
were trained on.  X1.5 already showed that corpus *size* (rather than alignment
method) accounts for most of the ``ft_ref`` advantage, and X4.3 would buy more
data.  This step tests the same claim from our own side first: train on nested
subsets of the corpus and see how T1 P@1 responds.

Method:

1. Take the first ``frac`` of ``wiki.<lang>.tok.txt`` for the *same* fraction in
   both languages.  Prefixes, not random samples, so the curve is reproducible
   from the file alone and a larger fraction strictly contains the smaller ones.
2. Train both languages into a fraction-specific ``--static-root``.
3. Evaluate T1 P@1 in both directions with the frozen candidate pools.

Because a larger fraction contains the smaller ones, the curve is a nested
comparison of the same corpus, not four independent samples.

Usage::

    uv run python analysis/x36_scaling_curve.py --system w2v
    uv run python analysis/x36_scaling_curve.py --system ft --fractions 0.1 0.25
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src import results_log  # noqa: E402
from src.embeddings import align, static  # noqa: E402
import numpy as np  # noqa: E402
from src.metrics import bootstrap_ci  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SCRATCH = Path.home() / "x36-scaling"
DEFAULT_FRACTIONS = (0.10, 0.25, 0.50, 1.00)


def subset_corpus(lang: str, fraction: float, target: Path) -> int:
    """Write the first ``fraction`` of the tokenised corpus and return the line count."""
    source = PROCESSED / f"wiki.{lang}.tok.txt"
    with source.open("r", encoding="utf-8") as handle:
        total = sum(1 for _ in handle)
    keep = max(1, int(round(total * fraction)))
    with source.open("r", encoding="utf-8") as handle, target.open("w", encoding="utf-8") as out:
        for index, line in enumerate(handle):
            if index >= keep:
                break
            out.write(line)
    return keep


def covered_test_words(system: str, root: Path, setting: str) -> set[str]:
    """Return the T1 test source words this fraction's vocabulary can embed.

    A smaller corpus has a smaller vocabulary, so ``min_count`` drops the rarer
    MUSE words.  Scoring each fraction on whatever it happens to cover would
    compare different query sets and manufacture a curve out of coverage loss.
    The caller intersects these across fractions and reports one fixed subset.
    """
    from src.tasks import bli as bli_module

    source_lang, _ = bli_module.parse_setting(setting)
    vectors = static.load(system, source_lang, static_root=root)
    dictionary = bli_module.read_dictionary(
        REPO_ROOT / "data" / "raw" / "muse" / f"{setting}.5000-6500.txt"
    )
    return {word for word in dictionary if word in vectors.key_to_index}


def evaluate_t1(
    system: str,
    root: Path,
    *,
    seed: int,
    results_dir: Path,
    keep_words: dict[str, set[str]] | None = None,
) -> dict[str, dict]:
    """Score both T1 directions for the vectors in ``root``.

    Uses ``bli.rank_csls`` with the frozen candidate pools, which is the same
    primitive ``run_eval.py`` calls, so a point on the curve means the same thing
    as a row in the results table.  ``keep_words`` restricts every fraction to an
    identical query set so the curve cannot be driven by coverage differences.
    """
    from src.retrieval import hubness_mean
    from src.tasks import bli as bli_module

    csls_k = int(static.load_models_config()["alignment"]["csls_k"])
    scored: dict[str, dict] = {}
    for setting in ("hi-en", "en-hi"):
        source_lang, target_lang = bli_module.parse_setting(setting)
        dictionary = bli_module.read_dictionary(
            REPO_ROOT / "data" / "raw" / "muse" / f"{setting}.5000-6500.txt"
        )
        source_candidates = [
            line.rstrip("\n")
            for line in (PROCESSED / f"candidates_{source_lang}.txt").open(encoding="utf-8")
            if line.strip()
        ]
        target_candidates = [
            line.rstrip("\n")
            for line in (PROCESSED / f"candidates_{target_lang}.txt").open(encoding="utf-8")
            if line.strip()
        ]
        pool = bli_module.build_pool(
            dictionary,
            setting=setting,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
        )
        keep = keep_words.get(setting) if keep_words else None
        rows_of_interest = [
            index for index, word in enumerate(pool.query_words)
            if keep is None or word in keep
        ]
        if not rows_of_interest:
            raise RuntimeError(f"no {setting} queries survive the fixed subset")

        source_vectors = static.load(system, source_lang, static_root=root)
        target_vectors = static.load(system, target_lang, static_root=root)
        pairs = align.read_pairs(
            REPO_ROOT / "data" / "raw" / "muse" / f"{setting}.0-5000.txt"
        )
        mapping, _ = align.fit_mapping(source_vectors, target_vectors, pairs)

        source_matrix = align.apply_mapping(
            static.vector_matrix(source_vectors, source_candidates), mapping
        )
        missing = [word for word in pool.query_words if word not in source_vectors]
        if missing:
            raise KeyError(f"{len(missing)} {setting} query words are OOV, e.g. {missing[:3]}")
        queries = align.apply_mapping(
            static.vector_matrix(source_vectors, pool.query_words), mapping
        )
        # run_eval l2-normalises the target matrix before scoring; skipping
        # this halves P@1, so it is load-bearing, not cosmetic.
        candidates = align.l2_normalize(
            static.vector_matrix(target_vectors, pool.candidate_words)
        )

        hubness = hubness_mean(source_matrix, candidates, csls_k)
        result = bli_module.rank_csls(
            queries[rows_of_interest], candidates,
            [pool.gold_indices[i] for i in rows_of_interest],
            source=source_matrix, csls_k=csls_k, hubness=hubness,
        )
        recall = float(np.mean(result.ranks <= 1))
        mrr = float(np.mean(1.0 / result.ranks))
        _, low, high = bootstrap_ci((result.ranks <= 1).astype(float), n=1000)
        scored[setting] = {
            "p1": recall, "mrr": mrr,
            "ci_low": low, "ci_high": high,
            "n_items": int(result.ranks.size),
        }
    return scored


def load_scored(results_dir: Path, system: str) -> dict[str, dict]:
    """Read the T1 rows ``run_eval`` just appended, keyed by setting."""
    frame = pd.read_csv(results_dir / "results.csv")
    frame = frame[(frame.system == system) & (frame.task == "t1_bli") & (frame.metric == "P@1")]
    scored: dict[str, dict] = {}
    for setting in ("hi-en", "en-hi"):
        rows = frame[frame.setting == setting]
        if rows.empty:
            raise RuntimeError(f"no T1 P@1 row for {system} {setting}")
        row = rows.iloc[-1]
        scored[setting] = {
            "p1": float(row.value),
            "mrr": float(
                frame[(frame.setting == setting) & (frame.metric == "MRR")].iloc[-1].value
            )
            if (frame[(frame.setting == setting) & (frame.metric == "MRR")]).shape[0]
            else float("nan"),
            "ci_low": float(row.ci_low) if pd.notna(row.ci_low) else float("nan"),
            "ci_high": float(row.ci_high) if pd.notna(row.ci_high) else float("nan"),
            "n_items": int(row.n_items),
        }
    return scored


def main(argv: list[str] | None = None) -> int:
    """Train the nested corpus fractions and record T1 P@1 against corpus size."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default="w2v", choices=sorted(static.SYSTEMS))
    parser.add_argument("--fractions", nargs="+", type=float, default=list(DEFAULT_FRACTIONS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=SCRATCH / "results",
        help="scratch results dir for the per-fraction evaluations; the curve is "
             "logged to the main log only at the end",
    )
    parser.add_argument("--keep-vectors", action="store_true", help="do not delete each fraction's vectors")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    # Pass 1: train every fraction and keep its vectors, so the query subset can
    # be intersected across fractions before anything is scored.
    trained: list[dict] = []
    for fraction in sorted(args.fractions):
        if fraction <= 0 or fraction > 1:
            raise SystemExit(f"fraction must be in (0, 1]: {fraction}")
        label = f"{fraction:.2f}".replace(".", "p")
        root = SCRATCH / f"{args.system}-frac{label}"
        root.mkdir(parents=True, exist_ok=True)
        corpora = {lang: SCRATCH / f"corpus-{label}.{lang}.tok.txt" for lang in ("hi", "en")}

        started = time.perf_counter()
        counts = {lang: subset_corpus(lang, fraction, path) for lang, path in corpora.items()}
        print(f"[{args.system}] fraction {fraction:.2f}: {counts} lines", flush=True)

        config = static.load_models_config()
        config["static"]["word2vec"]["workers"] = int(args.threads)
        config["static"]["fasttext"]["workers"] = int(args.threads)
        for lang, path in corpora.items():
            static.train(
                args.system, lang, seed=args.seed, config=config, corpus=path,
                static_root=root, force=False,
            )
            print(f"  trained {args.system}.{lang}", flush=True)
        for path in corpora.values():
            path.unlink(missing_ok=True)
        trained.append(
            {"fraction": fraction, "root": root, "counts": counts, "started": started}
        )

    # One fixed query set across every fraction, so the curve measures corpus
    # size and not the coverage each vocabulary happens to reach.
    common: dict[str, set[str]] = {}
    for setting in ("hi-en", "en-hi"):
        covered = []
        for item in trained:
            covered.append(covered_test_words(args.system, item["root"], setting))
        common[setting] = set.intersection(*covered) if covered else set()
        print(
            f"fixed query set for {setting}: {len(common[setting])} test words "
            f"covered by all {len(trained)} fractions",
            flush=True,
        )

    # Pass 2: evaluate each fraction on that fixed subset.
    rows: list[dict] = []
    for item in trained:
        fraction, root, counts, started = (
            item["fraction"], item["root"], item["counts"], item["started"]
        )
        scored = evaluate_t1(
            args.system, root, seed=args.seed, results_dir=args.results_dir,
            keep_words=common,
        )
        for direction, metrics in scored.items():
            rows.append(
                {
                    "system": args.system,
                    "fraction": fraction,
                    "setting": direction,
                    "lines_hi": counts["hi"],
                    "lines_en": counts["en"],
                    "p1": metrics["p1"],
                    "mrr": metrics["mrr"],
                    "ci_low": metrics["ci_low"],
                    "ci_high": metrics["ci_high"],
                    "n_items": metrics["n_items"],
                    "runtime_s": round(time.perf_counter() - started, 1),
                }
            )
            print(
                f"  {fraction:.2f} {direction}: P@1={metrics['p1']:.4f} "
                f"[{metrics['ci_low']:.4f}, {metrics['ci_high']:.4f}] n={metrics['n_items']}",
                flush=True,
            )
        if not args.keep_vectors:
            shutil.rmtree(root, ignore_errors=True)

    table = pd.DataFrame(rows)
    path = args.output_dir / f"x36_scaling_{args.system}.csv"
    table.to_csv(path, index=False)
    print(f"\nwrote {path}")
    print(table[["fraction", "setting", "p1", "mrr"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if not args.no_log:
        for row in rows:
            results_log.append_result(
                {
                    "system": f"{args.system}-frac{row['fraction']:.2f}",
                    "task": "t1_bli",
                    "setting": row["setting"],
                    "metric": "P@1",
                    "value": row["p1"],
                    "ci_low": row["ci_low"],
                    "ci_high": row["ci_high"],
                    "n_items": row["n_items"],
                    "runtime_s": row["runtime_s"],
                    "notes": (
                        f"X3.6 scaling curve; {row['fraction']:.0%} of the tokenised corpus "
                        f"({row['lines_hi']} hi / {row['lines_en']} en lines, "
                        f"same fraction both languages)"
                    ),
                },
                results_dir=args.results_dir,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
