"""X3.1: static training hyperparameter search, selected on MUSE-train cross-validation.

Allowed as written by D10/S19: the grid is selected **only** on the MUSE train
dictionary, never on test pairs, FLORES, XQuAD or MIRACL.  D44 fixes the grid and
requires one configuration applied to both languages and both models, so a win
must survive on `hi` and `en` and on `w2v` and `ft`.

Two separation rules the selection must respect:

1. **Do not select and report on the same band.**  The `hi-en_cvfreq` band is both
   the selection signal here and the "very-frequent band" that H2a uses (S41).
   The search therefore scores **folds 1-4** and treats **fold 5** as held out:
   fold 5 is never used to choose a configuration, so it can be reported as a
   clean number afterwards, for the tuned configuration and the frozen one alike.
2. **The candidate pools are frozen.**  A lower `min_count` only adds vocabulary,
   and the frozen pool is the intersection with the vocabulary every system had,
   so the pool stays valid and `build_candidates.py` is not re-run.  This keeps
   the 98,069 / 112,703 pools comparable across every configuration.

The search is staged, cheapest first: `epochs` x `min_count`, then `window`,
`negative` and `sample`, then the fastText n-gram range last.  Each stage keeps
the best configuration so far and only varies the next knob, which keeps the
number of trainings to roughly the sum of the grid sizes instead of the product.

Usage::

    uv run python analysis/x31_static_search.py --system w2v --stage base
    uv run python analysis/x31_static_search.py --system w2v --stage all
"""

from __future__ import annotations

import argparse
import itertools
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

from src.embeddings import align, static  # noqa: E402
from src.retrieval import hubness_mean  # noqa: E402
from src.tasks import bli  # noqa: E402

MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SEARCH_ROOT = Path.home() / "x31-search"
SETTING = "hi-en"
FOLDS = 5
SELECTION_FOLDS = (0, 1, 2, 3)  # fold 4 (the fifth) is held out, see the docstring
HELDOUT_FOLD = 4

# D44 fixes the grid; order matches the checklist.
STAGES: dict[str, list[dict]] = {
    "base": [
        {"epochs": epochs, "min_count": min_count}
        for epochs in (5, 10, 20)
        for min_count in (5, 3)
    ],
    "window": [{"window": window} for window in (3, 5, 10)],
    "negative": [{"negative": negative} for negative in (5, 10)],
    "sample": [{"sample": sample} for sample in (1e-3, 1e-4, 1e-5)],
    "ngram": [{"min_n": lo, "max_n": hi} for lo, hi in ((3, 6), (2, 5), (3, 5))],
}
STAGE_ORDER = ("base", "window", "negative", "sample", "ngram")


def load_candidates(lang: str) -> list[str]:
    """Load the frozen shared candidate vocabulary (never rebuilt, D44)."""
    path = PROCESSED / f"candidates_{lang}.txt"
    if not path.exists():
        raise SystemExit(f"{path} is missing; the search requires the frozen pools")
    return [line.rstrip("\n") for line in path.open("r", encoding="utf-8") if line.strip()]


def config_label(overrides: dict) -> str:
    """Return a filesystem-safe label that also hashes to a short id."""
    parts = [f"{key}{value}" for key, value in sorted(overrides.items())]
    text = "_".join(parts).replace(".", "p").replace("-", "m") if parts else "frozen"
    return text


def train_config(
    system: str, overrides: dict, *, seed: int, threads: int = 14
) -> Path | None:
    """Train both languages for one configuration into its own root; return the root.

    ``workers`` is raised to ``threads`` because D09 already accepts that gensim is
    not bit-exact under parallelism, and the search is a selection step, not a
    reported run.  The chosen configuration is retrained at the frozen
    ``workers=8`` afterwards.
    """
    root = SEARCH_ROOT / f"{system}-{config_label(overrides)}"
    root.mkdir(parents=True, exist_ok=True)
    for lang in ("hi", "en"):
        summary = root / f"{system}.{lang}.summary.json"
        if summary.exists():
            continue
        settings = [f"{key}={value}" for key, value in sorted(overrides.items())]
        settings.append(f"workers={threads}")
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_static.py"),
            "--system", system,
            "--lang", lang,
            "--seed", str(seed),
            "--static-root", str(root),
            "--set", *settings,
            "--log-level", "WARNING",
        ]
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
        if completed.returncode != 0:
            print(completed.stdout[-2000:], file=sys.stderr)
            print(completed.stderr[-4000:], file=sys.stderr)
            raise RuntimeError(f"training failed for {system} {lang} {overrides}")
        print(f"    trained {system}.{lang} in {time.perf_counter() - started:.0f}s", flush=True)
    # The n-gram tables are 9 GB per root and are never loaded by evaluation (D26).
    for stale in root.glob("*ngrams*"):
        stale.unlink()
    return root


def cv_ranks(
    root: Path,
    *,
    system: str,
    source_candidates: list[str],
    target_candidates: list[str],
    pool: bli.BLIPool,
    dictionary: dict,
    fold_of: dict[str, int],
    csls_k: int,
) -> dict[str, np.ndarray]:
    """Run the S24 cross-validation for one trained root and return pooled ranks.

    Returns a dict with the CSLS ranks for the selection folds and, separately, the
    held-out fold, so the caller can never accidentally select on the latter.
    """
    source_vectors = static.load(system, "hi", static_root=root)
    target_vectors = static.load(system, "en", static_root=root)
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
        train_pairs = [
            (source, target)
            for source in sorted(dictionary)
            if fold_of.get(source) != fold
            for target in dictionary[source]
        ]
        mapping, _ = align.fit_mapping(source_vectors, target_vectors, train_pairs)
        source_matrix = align.apply_mapping(static.vector_matrix(source_vectors, source_candidates), mapping)
        queries = align.apply_mapping(
            static.vector_matrix(source_vectors, [pool.query_words[index] for index in members]), mapping
        )
        golds = [pool.gold_indices[index] for index in members]
        hubness = hubness_mean(source_matrix, candidates, csls_k)
        ranks[members] = bli.rank_csls(
            queries, candidates, golds, source=source_matrix, csls_k=csls_k, hubness=hubness
        ).ranks

    selection_mask = np.zeros(pool.n_queries, dtype=bool)
    for fold in SELECTION_FOLDS:
        selection_mask[fold_indices[fold]] = True
    heldout_mask = np.zeros(pool.n_queries, dtype=bool)
    heldout_mask[fold_indices[HELDOUT_FOLD]] = True
    return {"all": ranks, "selection": ranks[selection_mask], "heldout": ranks[heldout_mask]}


def evaluate(root: Path, *, system: str, csls_k: int, seed: int) -> dict[str, float]:
    """Score one trained configuration on the MUSE-train CV."""
    source_candidates = load_candidates("hi")
    target_candidates = load_candidates("en")
    dictionary = bli.read_dictionary(MUSE_DIR / f"{SETTING}.0-5000.txt")
    pool = bli.build_pool(
        dictionary,
        setting=SETTING,
        source_candidates=source_candidates,
        target_candidates=target_candidates,
    )
    fold_of = bli.fold_assignment(sorted(dictionary), folds=FOLDS, seed=seed)
    ranks = cv_ranks(
        root,
        system=system,
        source_candidates=source_candidates,
        target_candidates=target_candidates,
        pool=pool,
        dictionary=dictionary,
        fold_of=fold_of,
        csls_k=csls_k,
    )
    return {
        "p1_selection": float(np.mean(ranks["selection"] <= 1)),
        "p5_selection": float(np.mean(ranks["selection"] <= 5)),
        "p1_heldout": float(np.mean(ranks["heldout"] <= 1)),
        "p5_heldout": float(np.mean(ranks["heldout"] <= 5)),
        "heldout_mrr": float(np.mean(1.0 / ranks["heldout"])),
        "n_selection": int(ranks["selection"].size),
        "n_heldout": int(ranks["heldout"].size),
    }


def _cached(candidate: dict, rows: list[dict], *, stage: str, system: str) -> dict | None:
    """Return a previously computed row for the same configuration, if any.

    The CSV written at the end of a run is the resume cache: the search is long
    enough that it will be interrupted, and re-training a configuration whose
    number is already known would waste hours.
    """
    label = config_label(candidate)
    for row in rows:
        if row.get("config") == label and row.get("system") == system:
            return row
    return None


def run_stage(
    stage: str,
    best: dict,
    *,
    system: str,
    csls_k: int,
    seed: int,
    threads: int,
    rows: list[dict],
    scratch_path: Path,
) -> dict:
    """Train and score every candidate of one stage, returning the best overall.

    FastText n-gram settings are meaningless for Word2Vec, so the ``ngram`` stage
    is skipped for ``w2v`` rather than recording a no-op row.
    """
    if stage == "ngram" and system != "ft":
        print(f"  skipping stage {stage} for {system} (n-gram range is fastText-only)")
        return best
    candidates = [dict(best, **delta) for delta in STAGES[stage]]
    scored: list[tuple[dict, dict[str, float]]] = []
    for candidate in candidates:
        label = config_label(candidate)
        cached = _cached(candidate, rows, stage=stage, system=system)
        if cached is not None:
            print(f"  [{system}] {stage}: {label} (cached)", flush=True)
            rows.append(cached)
            scored.append((candidate, cached))
            continue
        print(f"  [{system}] {stage}: {label}", flush=True)
        root = train_config(system, candidate, seed=seed, threads=threads)
        try:
            metrics = evaluate(root, system=system, csls_k=csls_k, seed=seed)
        finally:
            # Keep only the CSV: a root is 1-5 GB and the search trains dozens of
            # configurations, so leaving them behind would fill the disk.
            shutil.rmtree(root, ignore_errors=True)
        row = {"system": system, "stage": stage, "config": label, **candidate, **metrics}
        rows.append(row)
        # Flush after every configuration.  A twelve-hour search that loses its
        # finished configurations to a crash has to start from nothing, and an
        # interrupted run resumes from these rows via _cached().
        pd.DataFrame(rows).to_csv(scratch_path, index=False)
        print(
            f"    selection P@1={metrics['p1_selection']:.4f}  "
            f"heldout P@1={metrics['p1_heldout']:.4f}",
            flush=True,
        )
        scored.append((candidate, metrics))
    # Selection uses the selection folds only; the held-out fold is recorded, not used.
    winner = max(scored, key=lambda item: (item[1]["p1_selection"], item[1]["p5_selection"]))
    print(f"  [{system}] stage {stage} winner: {config_label(winner[0])} "
          f"(selection P@1={winner[1]['p1_selection']:.4f})", flush=True)
    return winner[0]


def main(argv: list[str] | None = None) -> int:
    """Run the staged search for one system and write the audit table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=sorted(static.SYSTEMS), default="w2v")
    parser.add_argument("--stages", nargs="+", default=list(STAGE_ORDER), choices=list(STAGE_ORDER))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--start-from",
        type=Path,
        default=None,
        help="JSON of the configuration to start from (to carry w2v winners into fastText)",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csls_k = int(static.load_models_config()["alignment"]["csls_k"])
    best: dict = {}
    if args.start_from and args.start_from.exists():
        best = json.loads(args.start_from.read_text(encoding="utf-8"))
        print(f"starting from {args.start_from}: {best}")

    rows: list[dict] = []
    previous = args.output_dir / f"x31_search_{args.system}.csv"
    if previous.exists():
        existing = pd.read_csv(previous)
        rows.extend(existing.to_dict("records"))
        print(f"resuming with {len(rows)} rows from {previous}")
    scratch_path = args.output_dir / f"x31_search_{args.system}.csv"
    for stage in STAGE_ORDER:
        if stage not in args.stages:
            continue
        best = run_stage(
            stage, best, system=args.system, csls_k=csls_k, seed=args.seed,
            threads=args.threads, rows=rows, scratch_path=scratch_path,
        )

    if not rows:
        raise SystemExit("no stage was run")
    table = pd.DataFrame(rows)
    path = args.output_dir / f"x31_search_{args.system}.csv"
    table.to_csv(path, index=False)
    print(f"\nwrote {path}")

    chosen = args.output_dir / f"x31_chosen_{args.system}.json"
    chosen.write_text(json.dumps(best, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {chosen}: {best}")

    print("\nselection-fold ranking (the heldout column is NOT used to choose):")
    display = table.sort_values("p1_selection", ascending=False)[
        ["stage", "config", "p1_selection", "p5_selection", "p1_heldout"]
    ]
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
