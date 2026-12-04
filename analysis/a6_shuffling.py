"""A6 (S39): does word shuffling hurt only the pretrained models (H3)?

H3 predicts that destroying word order hurts the pretrained sentence encoders
and leaves the averaging (static) systems untouched.  To measure it honestly the
comparison uses three query conditions:

1. **original** — the evaluation text as it is;
2. **re-joined control** — the same text tokenized with the shared tokenizer and
   joined by single spaces.  This isolates order from *tokenization*: the
   original sentence and its re-joined form have the same token multiset, so any
   difference between 1 and 2 is a preprocessing effect, not an order effect;
3. **shuffled** — the re-joined tokens permuted with a fixed seed, averaged over
   several seeds.

The shuffle effect is **(3) minus (2)**, so it measures pure word-order
sensitivity and not the punctuation/spacing changes of the control.  Documents
are never changed; only queries are re-encoded, and only for the encoders.  The
static SIF systems and monolingual BM25 score a bag of words, so by construction
their drop is exactly 0; this script *asserts* that on the measured ranks rather
than assuming it, which is the sanity check the plan asks for.

Two systems need a caveat and are reported separately:

* ``bm25_mt`` on a cross-lingual task sends the shuffled Hindi through machine
  translation, which is order-sensitive, so its drop is *not* expected to be 0.
* translate-test rows (``<system>-tt``) have the same property and are reported
  with ``bm25_mt`` rather than with the direct systems.

Rows are written to ``results/analysis/shuffle.csv`` and a figure of the drops
per pretrained system goes to ``results/plots/shuffle_drop``.

Usage::

    uv run python analysis/a6_shuffling.py --tasks t2_flores
    uv run python analysis/a6_shuffling.py --tasks t2_flores t3_xquad --seeds 5
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.metrics import paired_bootstrap_diff  # noqa: E402
from src.tasks import parallel, xquad  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
PLOT_DIR = REPO_ROOT / "results" / "plots"
FLORES_DIR = REPO_ROOT / "data" / "raw" / "flores"
XQUAD_DIR = REPO_ROOT / "data" / "raw" / "xquad"
PROCESSED = REPO_ROOT / "data" / "processed"
DEFAULT_CSV = ANALYSIS_DIR / "shuffle.csv"

LOGGER = logging.getLogger("a6_shuffling")

# Systems whose score depends only on the token multiset: their drop must be 0.
BAG_OF_WORDS = ("w2v", "ft", "ft_ref")
# Systems whose cross-lingual path runs through MT (order-sensitive).
MT_DEPENDENT = ("bm25_mt",)
# Direct (no-MT) systems per task.
DIRECT_T2 = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")
DIRECT_T3 = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")

CONDITIONS = ("original", "rejoined")


def load_run_eval():
    """Import ``scripts/run_eval.py`` as a module to reuse its vector helpers.

    ``static_vectors`` and ``direction_mapping`` are memoized so a large
    pretrained vector file (``ft_ref`` is 5.7 GB on disk) is loaded once per run
    rather than once per query condition.  The loaded matrix itself is small, so
    the cache is cheap; the repeated *loading* was the expensive part.
    """
    import functools

    path = REPO_ROOT / "scripts" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval_helpers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    module.static_vectors = functools.lru_cache(maxsize=8)(module.static_vectors)
    return module


def _mapping_args():
    """Return an argparse namespace that makes ``direction_mapping`` fit Procrustes.

    ``direction_mapping`` takes the full run namespace so it can honour a
    ``--mapping-dir`` override; here we always want the frozen Procrustes map,
    so ``mapping_dir`` is ``None``.
    """
    import argparse

    return argparse.Namespace(mapping_dir=None, static_root=None)


def requery(texts: Sequence[str], lang: str, condition: str, *, seed: int = 0) -> list[str]:
    """Return the query texts under one condition.

    ``original`` returns the texts unchanged; ``rejoined`` tokenizes and joins
    with single spaces; ``shuffled`` permutes the re-joined tokens with ``seed``.
    """
    if condition == "original":
        return list(texts)
    if condition == "rejoined":
        return [" ".join(tokenize(text, lang)) for text in texts]
    if condition == "shuffled":
        rng = np.random.default_rng(seed)
        result = []
        for text in texts:
            tokens = tokenize(text, lang)
            result.append(" ".join(tokens[index] for index in rng.permutation(len(tokens))))
        return result
    raise ValueError(f"unknown condition {condition!r}")


def same_multiset(a: str, b: str, lang: str) -> bool:
    """Return whether two texts tokenize to the same multiset (order aside)."""
    from collections import Counter

    return Counter(tokenize(a, lang)) == Counter(tokenize(b, lang))


def _ranks_from_scores(scores: np.ndarray, gold_indices: Sequence[Sequence[int]]) -> np.ndarray:
    """Return the 1-based rank of the best gold item for each query row."""
    from src.retrieval import rank_of_gold

    ranks = np.empty(scores.shape[0], dtype=np.int64)
    for index, gold in enumerate(gold_indices):
        ranks[index] = rank_of_gold(scores[index], gold)
    return ranks


def _top1(ranks: np.ndarray) -> np.ndarray:
    """Return the 0/1 top-1 hit vector from ranks."""
    return (ranks <= 1).astype(float)


def build_documents(system: str, pool, *, helper, task: str = "t2_flores") -> np.ndarray:
    """Return the document matrix for one system; it never depends on the query.

    Building it once per system (rather than once per condition) keeps the
    expensive part — encoding 2,009 or 10,240 documents, or loading a large
    pretrained vector file — out of the shuffle loop.
    """
    if system in ("labse", "me5", "muril"):
        from src.embeddings import encoders

        if task == "t2_flores":
            return np.asarray(
                encoders.encode(
                    system, list(pool.candidate_texts), "sentence", dataset="flores", lang=pool.candidate_lang
                )
            )
        return np.asarray(
            encoders.encode(
                system,
                list(pool.candidate_texts),
                "passage",
                dataset="t3_xquad",
                lang=pool.doc_lang,
                kind_tag="passage",
            )
        )
    if system in BAG_OF_WORDS:
        if task == "t2_flores":
            documents, _ = helper.sif_matrix(system, pool.candidate_lang, list(pool.candidate_texts), None)
        else:
            documents, _ = helper.t3_paragraph_matrix(system, pool.doc_lang, list(pool.candidate_texts), None)
        return np.asarray(documents)
    raise ValueError(f"unsupported system for documents: {system!r}")


def evaluate_queries(
    system: str,
    pool,
    condition: str,
    documents: np.ndarray,
    *,
    helper,
    seed: int = 0,
    task: str = "t2_flores",
) -> np.ndarray:
    """Return per-query ranks for one system under one query condition.

    ``documents`` is the fixed document matrix from :func:`build_documents`.  Only
    the query side changes between conditions.
    """
    query_texts = requery(pool.query_texts, pool.query_lang, condition, seed=seed)
    if system in ("labse", "me5", "muril"):
        from src.embeddings import encoders

        if task == "t2_flores":
            queries = encoders.encode(
                system,
                query_texts,
                "sentence",
                dataset="shuffle_t2",
                lang=pool.query_lang,
                kind_tag=condition if condition != "shuffled" else f"shuffled{seed}",
            )
        else:
            queries = encoders.encode(
                system,
                query_texts,
                "query",
                dataset="shuffle_t3",
                lang=pool.query_lang,
                kind_tag=condition if condition != "shuffled" else f"shuffled{seed}",
            )
    elif system in BAG_OF_WORDS:
        if system == "ft_ref":
            mapping = None
        else:
            target_lang = pool.candidate_lang if task == "t2_flores" else pool.doc_lang
            mapping, _ = helper.direction_mapping(
                _mapping_args(), system, pool.setting, pool.query_lang, target_lang
            )
        if task == "t2_flores":
            queries, _ = helper.sif_matrix(system, pool.query_lang, query_texts, mapping)
        else:
            queries, _ = helper.t3_paragraph_matrix(system, pool.query_lang, query_texts, mapping)
    else:
        raise ValueError(f"unsupported system for a direct condition: {system!r}")

    scores = np.asarray(queries, dtype=np.float32) @ np.asarray(documents, dtype=np.float32).T
    return _ranks_from_scores(scores, pool.gold_indices)


def evaluate_bm25_mt(pool, condition: str, *, helper, seed: int = 0) -> np.ndarray:
    """Return per-query ranks for ``bm25_mt`` under one query condition.

    The Hindi query (in its condition form) is machine-translated and then scored
    with English BM25.  Because translation is order-sensitive, this row is
    reported separately from the direct systems.
    """
    from src.mt import translate_cached
    from src.rankers import bm25_rank

    queries = requery(pool.query_texts, pool.query_lang, condition, seed=seed)
    cache = PROCESSED / "flores_hi2en.tsv"
    # Cache is per-source-text and persistent: the original and re-joined queries
    # are the same strings as the frozen run (a cache hit), and only each shuffled
    # condition adds new strings.  ``force=False`` therefore translates only what
    # is genuinely new instead of re-translating 2,009 sentences six times.
    translations = translate_cached(queries, cache, force=False)
    result = bm25_rank(translations, list(pool.candidate_texts), pool.gold_indices, lang="en")
    return result.ranks


def shuffle_effect_table(
    ranks: dict[str, dict[str, np.ndarray]], *, n_boot: int, seed: int
) -> pd.DataFrame:
    """Return the shuffle effect per system: mean over seeds of (shuffled - rejoined).

    ``ranks[system][condition]`` is a per-query rank vector; ``"shuffled"`` holds
    the *mean* top-1 hit rate over seeds per query (a fraction in ``[0, 1]``), so
    the difference is well defined per query and can be bootstrapped paired.
    """
    rows = []
    for system, blocks in ranks.items():
        rejoined = _top1(blocks["rejoined"])
        original = _top1(blocks["original"])
        shuffled_mean = blocks["shuffled_mean"]
        mean, low, high, p_value = paired_bootstrap_diff(
            shuffled_mean, rejoined, n=n_boot, seed=seed
        )
        control_mean, control_low, control_high, _ = paired_bootstrap_diff(
            original, rejoined, n=n_boot, seed=seed
        )
        rows.append(
            {
                "system": system,
                "n_items": int(len(rejoined)),
                "top1_original": float(original.mean()),
                "top1_rejoined": float(rejoined.mean()),
                "top1_shuffled": float(shuffled_mean.mean()),
                "control_effect": control_mean,
                "control_ci_low": control_low,
                "control_ci_high": control_high,
                "shuffle_effect": mean,
                "shuffle_ci_low": low,
                "shuffle_ci_high": high,
                "p_two_sided_approx": p_value,
                "bag_of_words": system in BAG_OF_WORDS,
            }
        )
    return pd.DataFrame(rows)


def make_plot(table: pd.DataFrame, path: Path) -> None:
    """Write the shuffle-drop figure (PDF and PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = table.sort_values("shuffle_effect")
    positions = np.arange(len(table))
    values = table["shuffle_effect"].to_numpy()
    low = values - table["shuffle_ci_low"].to_numpy()
    high = table["shuffle_ci_high"].to_numpy() - values
    colors = ["#999999" if flag else "#c44e52" for flag in table["bag_of_words"]]

    figure, axis = plt.subplots(figsize=(7.0, 0.4 * len(table) + 1.6))
    axis.barh(positions, values, color=colors)
    axis.errorbar(values, positions, xerr=[low, high], fmt="none", ecolor="black", capsize=3)
    axis.axvline(0.0, color="grey", linewidth=0.8)
    axis.set_yticks(positions)
    axis.set_yticklabels(table["system"])
    axis.set_xlabel("shuffle effect on top-1 (shuffled - re-joined)")
    axis.set_title("Word-shuffling sensitivity")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(figure)


def run_task(task: str, *, seeds: int, n_boot: int, seed: int, mt_seeds: int | None = None) -> pd.DataFrame:
    """Run the three conditions for every eligible system on one task.

    ``mt_seeds`` limits the shuffle seeds for the ``bm25_mt`` row only: it
    re-translates every shuffled query through MT, which is far slower than a
    cached encoder pass, and it is a separately-reported row.  ``None`` uses the
    same ``seeds`` count as the direct systems.
    """
    helper = load_run_eval()
    data = helper.load_yaml(helper.DATA_CONFIG_PATH)

    if task == "t2_flores":
        pairs = helper.flores_pairs_for_task(data)
        pool = parallel.build_pool(pairs, "hi-en")
        systems = DIRECT_T2
    elif task == "t3_xquad":
        xquad_data, pools = helper.t3_queries_and_pools(argparse.Namespace(), data)
        pool = xquad.build_pool(xquad_data, setting="hi-en", pools=pools)
        systems = DIRECT_T3
    else:
        raise SystemExit(f"unsupported task {task!r}")

    LOGGER.info("%s hi-en: %d queries, %d candidates", task, pool.n_queries, pool.n_candidates)
    ranks: dict[str, dict[str, np.ndarray]] = {}

    for system in systems:
        LOGGER.info("%s %s: building documents once", task, system)
        documents = build_documents(system, pool, helper=helper, task=task)
        LOGGER.info("%s %s: original", task, system)
        original = evaluate_queries(system, pool, "original", documents, helper=helper, task=task)
        LOGGER.info("%s %s: rejoined", task, system)
        rejoined = evaluate_queries(system, pool, "rejoined", documents, helper=helper, task=task)
        shuffled_top1 = []
        for condition_seed in range(seeds):
            LOGGER.info("%s %s: shuffled seed %d", task, system, condition_seed)
            ranks_seed = evaluate_queries(
                system, pool, "shuffled", documents, helper=helper, seed=condition_seed, task=task
            )
            shuffled_top1.append(_top1(ranks_seed))
        shuffled_mean = np.mean(np.vstack(shuffled_top1), axis=0)

        if system in BAG_OF_WORDS:
            # The plan's H3 sanity check: a bag-of-words score cannot depend on order.
            if not np.array_equal(original, rejoined) or not np.allclose(shuffled_mean, _top1(rejoined)):
                raise AssertionError(
                    f"{system} is a bag-of-words system but its ranks changed under shuffling; "
                    "this violates the order-invariance H3 relies on"
                )
        ranks[system] = {
            "original": original,
            "rejoined": rejoined,
            "shuffled_mean": shuffled_mean,
        }

    # bm25_mt is reported separately: its cross-lingual path translates the
    # shuffled Hindi, which is order-sensitive, so its drop is real and not
    # expected to be 0 (checklist X5.3).
    if task == "t2_flores":
        LOGGER.info("%s bm25_mt: original / rejoined / shuffled", task)
        effective_mt_seeds = seeds if mt_seeds is None else mt_seeds
        bag = {}
        bag["original"] = evaluate_bm25_mt(pool, "original", helper=helper)
        bag["rejoined"] = evaluate_bm25_mt(pool, "rejoined", helper=helper)
        shuffled_top1 = []
        for condition_seed in range(effective_mt_seeds):
            ranks_seed = evaluate_bm25_mt(pool, "shuffled", helper=helper, seed=condition_seed)
            shuffled_top1.append(_top1(ranks_seed))
        bag["shuffled_mean"] = np.mean(np.vstack(shuffled_top1), axis=0)
        ranks["bm25_mt"] = bag

    table = shuffle_effect_table(ranks, n_boot=n_boot, seed=seed)
    table.insert(0, "task", task)
    table.insert(1, "setting", "hi-en")
    table["mt_dependent"] = table["system"].isin(MT_DEPENDENT)
    return table


def main(argv: list[str] | None = None) -> int:
    """Run the shuffling analysis for the requested tasks and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=["t2_flores", "t3_xquad"], choices=["t2_flores", "t3_xquad"])
    parser.add_argument("--seeds", type=int, default=5, help="number of shuffle seeds")
    parser.add_argument(
        "--mt-seeds",
        type=int,
        default=1,
        help="shuffle seeds for the slow bm25_mt row only (MT re-translates each shuffle)",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    tables = [
        run_task(task, seeds=args.seeds, n_boot=args.n_boot, seed=args.seed, mt_seeds=args.mt_seeds)
        for task in args.tasks
    ]
    table = pd.concat(tables, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    for task in args.tasks:
        block = table[table["task"] == task]
        print(
            f"\n### {task} hi-en shuffle effect (shuffled - re-joined, {args.seeds} seeds; "
            f"bm25_mt uses {args.mt_seeds} because it re-translates each shuffle)"
        )
        print(
            block[["system", "top1_original", "top1_rejoined", "top1_shuffled", "shuffle_effect", "shuffle_ci_low", "shuffle_ci_high"]]
            .to_string(index=False, float_format=lambda value: f"{value:.4f}")
        )

    if not args.no_plot:
        for task in args.tasks:
            block = table[table["task"] == task]
            make_plot(block, PLOT_DIR / f"shuffle_drop_{task}")
        print(f"\nwrote {PLOT_DIR}/shuffle_drop_*.pdf and *.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
