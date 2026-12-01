"""X3.2: tune SIF's weighting constant ``a`` and the number of removed components.

D42 allows FLORES ``dev`` to select SIF parameters; ``devtest`` is reported and
never used to choose.  The same rule as the MT choice (X2.1), for the same
reason: dev is the selection set and devtest is the honest number.

Two questions are answered:

1. **How sensitive is SIF to ``a`` and to the component count?**  The default is
   ``a = 1e-3`` and one removed component.  If the surface is flat the default
   stands and the report says so; if it is not, the dev-selected setting is used
   for the tuned static rows.
2. **Does removing more components help?**  The first component is the shared
   direction that dominates sentence vectors (D29); a second or third may carry
   residual anisotropy, which is exactly what X3.2 asks about.

The grid runs on the **frozen** vectors first, so the sensitivity is visible
without waiting for X3.1, and re-running after the search is a flag change.

Usage::

    uv run python analysis/x32_sif_tuning.py --system ft
    uv run python analysis/x32_sif_tuning.py --system w2v --static-root ~/x31-.../final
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

from src.embeddings import align, sentence_vectors, static  # noqa: E402
from src.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from src.tasks import parallel  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
FLORES = REPO_ROOT / "data" / "raw" / "flores"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
A_GRID = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
COMPONENT_GRID = (0, 1, 2, 3)


def flores_split(split: str) -> parallel.ParallelPool:
    """Return the FLORES ``hi-en`` pool for one split."""
    pairs = parallel.load_flores_pairs(FLORES, splits=(split,))
    return parallel.build_pool(pairs, "hi-en")


def vector_table(vectors, words: list[str]) -> dict[str, np.ndarray]:
    """Return ``word -> vector`` for the words present, in one bulk lookup."""
    present = [word for word in words if word in vectors]
    if not present:
        return {}
    matrix = np.asarray([vectors[word] for word in present], dtype=np.float32)
    return {word: matrix[index] for index, word in enumerate(present)}


def fit_components(vectors, counts, total, texts: list[str], lang: str, *, n_components: int):
    """Fit the ``n_components`` principal components on held-out text (D03)."""
    if n_components == 0:
        return None
    sentences = sentence_vectors.sample_fit_sentences(
        PROCESSED / f"wiki.{lang}.para.tsv", lang, shard="fit", limit=50_000, seed=42
    )
    tokens = [tokenize(sentence, lang) for sentence in sentences]
    needed = sorted({token for row in tokens for token in row})
    table = vector_table(vectors, needed)
    composed, _ = sentence_vectors.compose_sif(
        tokens, table, counts, total, dim=int(vectors.vector_size), pc=None
    )
    return sentence_vectors.fit_pc(composed, n_components=n_components)


def compose(
    texts: list[str], vectors, counts, total, *, lang: str, a: float, pc
) -> np.ndarray:
    """Compose SIF vectors for ``texts`` under one configuration."""
    tokens = [tokenize(text, lang) for text in texts]
    needed = sorted({token for row in tokens for token in row})
    table = vector_table(vectors, needed)
    matrix, _ = sentence_vectors.compose_sif(
        tokens, table, counts, total, dim=int(vectors.vector_size), a=a, pc=pc
    )
    return matrix


def evaluate(
    system: str,
    split: str,
    *,
    a: float,
    pc,
    static_root: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ranks, top1, mrrs)`` for one FLORES split under one configuration."""
    pool = flores_split(split)
    root = static.STATIC_ROOT if static_root is None else static_root
    source_vectors = static.load(system, "hi", static_root=root)
    target_vectors = static.load(system, "en", static_root=root)
    pairs = align.read_pairs(REPO_ROOT / "data" / "raw" / "muse" / "hi-en.0-5000.txt")
    mapping, _ = align.fit_mapping(source_vectors, target_vectors, pairs)

    counts_hi, total_hi = sentence_vectors.read_word_counts(PROCESSED / "wordcounts_hi.tsv")
    counts_en, total_en = sentence_vectors.read_word_counts(PROCESSED / "wordcounts_en.tsv")

    # The mapping is applied first, then SIF (S25), so both sides live in English space.
    query_tokens = [tokenize(text, "hi") for text in pool.query_texts]
    needed_hi = sorted({token for row in query_tokens for token in row})
    table_hi = vector_table(source_vectors, needed_hi)
    mapped = {word: align.apply_mapping(np.asarray([vec]), np.asarray(mapping))[0] for word, vec in table_hi.items()}
    query_vectors, _ = sentence_vectors.compose_sif(
        query_tokens, mapped, counts_hi, total_hi, dim=300, a=a, pc=pc
    )

    candidate_vectors = compose(
        pool.candidate_texts, target_vectors, counts_en, total_en, lang="en", a=a, pc=pc
    )
    result = parallel.retrieve_by_cosine(query_vectors, candidate_vectors, pool.gold_indices)
    return result.ranks, (result.ranks <= 1).astype(float), 1.0 / result.ranks


def main(argv: list[str] | None = None) -> int:
    """Run the SIF grid, select on dev and report devtest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", default="ft", choices=sorted(static.SYSTEMS))
    parser.add_argument("--static-root", type=Path, default=None, help="trained vectors (default: frozen)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    root = static.STATIC_ROOT if args.static_root is None else args.static_root
    source_vectors = static.load(args.system, "hi", static_root=root)
    target_vectors = static.load(args.system, "en", static_root=root)
    counts_hi, total_hi = sentence_vectors.read_word_counts(PROCESSED / "wordcounts_hi.tsv")
    counts_en, total_en = sentence_vectors.read_word_counts(PROCESSED / "wordcounts_en.tsv")

    rows: list[dict] = []
    cache: dict[int, object] = {}
    for n_components in COMPONENT_GRID:
        started = time.perf_counter()
        # One component matrix per count, fitted on held-out Wikipedia text (D03).
        pc = fit_components(source_vectors, counts_hi, total_hi, [], "hi", n_components=n_components)
        cache[n_components] = pc
        for a in A_GRID:
            dev_ranks, dev_top1, dev_mrr = evaluate(
                args.system, "dev", a=a, pc=pc, static_root=args.static_root
            )
            devtest_ranks, devtest_top1, _ = evaluate(
                args.system, "devtest", a=a, pc=pc, static_root=args.static_root
            )
            rows.append(
                {
                    "system": args.system,
                    "static_root": str(args.static_root) if args.static_root else "frozen",
                    "n_components": n_components,
                    "a": a,
                    "dev_acc1": float(dev_top1.mean()),
                    "dev_mrr": float(dev_mrr.mean()),
                    "devtest_acc1": float(devtest_top1.mean()),
                    "n_dev": int(dev_top1.size),
                    "n_devtest": int(devtest_top1.size),
                    "runtime_s": round(time.perf_counter() - started, 1),
                }
            )
            print(
                f"  components={n_components} a={a:<8g} dev Acc@1={dev_top1.mean():.4f} "
                f"devtest Acc@1={devtest_top1.mean():.4f}",
                flush=True,
            )

    table = pd.DataFrame(rows)
    path = args.output_dir / f"x32_sif_grid_{args.system}.csv"
    table.to_csv(path, index=False)

    # Selection uses dev only (D42); devtest is reported, never chosen on.
    best = table.sort_values(["dev_mrr", "dev_acc1"], ascending=False).iloc[0]
    default = table[(table.n_components == 1) & (table.a == 1e-3)].iloc[0]
    print(f"\nwrote {path}")
    print(
        f"selected on dev: components={int(best.n_components)} a={best.a:g} "
        f"(dev Acc@1 {best.dev_acc1:.4f}, devtest {best.devtest_acc1:.4f})"
    )
    print(
        f"frozen default: components=1 a=1e-3 "
        f"(dev Acc@1 {default.dev_acc1:.4f}, devtest {default.devtest_acc1:.4f})"
    )
    spread = table.devtest_acc1.max() - table.devtest_acc1.min()
    print(f"devtest spread across the whole grid: {spread:.4f}  (effect-size floor is 0.018 at T1, 0.01 at T3)")
    summary = {
        "system": args.system,
        "static_root": str(args.static_root) if args.static_root else "frozen",
        "selected_on": "dev_mrr",
        "selected": {"n_components": int(best.n_components), "a": float(best.a)},
        "default": {"n_components": 1, "a": 1e-3},
        "devtest_spread": float(spread),
    }
    (args.output_dir / f"x32_sif_summary_{args.system}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
