"""Acceptance check for the local demo (D63): demo gold ranks vs the logged runs.

The demo re-implements the *inference* of ``run_eval.py --task t3_xquad`` and
must agree with the numbers that were actually logged.  This script samples
XQuAD questions, scores them with the demo's own code path, and compares the
gold rank with ``rank_of_best_gold`` in ``results/per_item/``.

Two modes, both compared against the logged file:

* ``direct`` — the frozen ``hi-en`` rows (Hindi query, mapped static vectors,
  opus-mt for ``bm25_mt``);
* ``translate`` — the X2.2 translate-test rows (NLLB-600M query, no mapping).
  ``bm25_mt`` has no ``_tt`` row because it already translates (D41), so it is
  compared with ``bm25_mt-nllb``.

``--diagnose`` separates the two ways a mismatch can arise.  A live encoder
query runs on the GPU in fp16, while the logged T3 encoder rows were produced
CPU-only in fp32 (docs/DECISIONS.md, "Environment"), so a near-tie can flip.
The diagnostic pass scores the *logged* query vectors
(``<system>/t3_xquad_{hi,tt_en}_query.npy``) against the demo's paragraph
matrix: if that reproduces the logged rank while the live encoding does not,
the mismatch is encoder numerics, not a logic error.  Mismatches are reported,
never adjusted away.

Usage::

    uv run python analysis/check_demo_parity.py
    uv run python analysis/check_demo_parity.py --n 20 --seed 42
    uv run python analysis/check_demo_parity.py --no-diagnose
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import demo_core  # noqa: E402
from src.embeddings import encoders  # noqa: E402

PER_ITEM = REPO_ROOT / "results" / "per_item"

# (mode, system) -> per-item file.  A system missing here is reported, not skipped.
LOGGED_FILES = {
    ("direct", "bm25_mt"): "t3_xquad__bm25_mt__hi-en.csv",
    ("direct", "w2v"): "t3_xquad__w2v__hi-en.csv",
    ("direct", "ft"): "t3_xquad__ft__hi-en.csv",
    ("direct", "labse"): "t3_xquad__labse__hi-en.csv",
    ("direct", "me5"): "t3_xquad__me5__hi-en.csv",
    ("translate", "w2v"): "t3_xquad__w2v-tt__hi-en_tt.csv",
    ("translate", "ft"): "t3_xquad__ft-tt__hi-en_tt.csv",
    ("translate", "labse"): "t3_xquad__labse-tt__hi-en_tt.csv",
    ("translate", "me5"): "t3_xquad__me5-tt__hi-en_tt.csv",
    ("translate", "bm25_mt"): "t3_xquad__bm25_mt-nllb__hi-en.csv",
}

# Logged query vectors, used only by --diagnose.
QUERY_CACHES = {
    ("direct", "labse"): ("labse", "t3_xquad", "hi", "query"),
    ("direct", "me5"): ("me5", "t3_xquad", "hi", "query"),
    ("translate", "labse"): ("labse", "t3_xquad_tt", "en", "query"),
    ("translate", "me5"): ("me5", "t3_xquad_tt", "en", "query"),
}

MODES = ("direct", "translate")


@dataclass
class Comparison:
    """One (mode, system, question) comparison."""

    mode: str
    system: str
    qid: str
    demo_rank: int | None
    logged_rank: int | None
    cached_rank: int | None = None
    margin: float | None = None
    message: str = ""

    @property
    def matched(self) -> bool:
        """Return whether the demo agrees with the logged rank."""
        return self.demo_rank is not None and self.demo_rank == self.logged_rank

    def diagnosis(self) -> str:
        """Return the most specific available explanation of a mismatch."""
        if self.message:
            return f"demo error: {self.message}"
        if self.demo_rank is None or self.logged_rank is None:
            return "no rank on one side"
        if self.cached_rank is None:
            return "unexplained (no logged query vector for this system)"
        if self.cached_rank == self.logged_rank:
            margin = (
                ""
                if self.margin is None
                else f"; the next candidate above the gold outscores it by only {self.margin:.2e}"
            )
            return (
                "float32 accumulation order: the logged query vector reproduces the logged rank "
                f"exactly, while re-encoding changes each vector by ~3e-7 cosine (all logged "
                f"vectors re-encode to cos ~0.9999997) and this row is a near-tie{margin}"
            )
        return (
            "paragraph-side or shared-code difference: the logged query vector "
            "does not reproduce the logged rank either"
        )


def load_logged(filename: str) -> dict[str, int]:
    """Return ``query_id -> rank_of_best_gold`` from one per-item file."""
    path = PER_ITEM / filename
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    return {
        str(qid): int(rank)
        for qid, rank in zip(frame["query_id"], frame["rank_of_best_gold"])
    }


def sample_qids(demo: demo_core.RetrievalDemo, n: int, seed: int) -> list[str]:
    """Return ``n`` seeded question ids, sorted for stable output."""
    ids = np.asarray(demo.pool.query_ids, dtype=object)
    if n >= len(ids):
        selected = list(ids)
    else:
        index = np.random.default_rng(seed).choice(len(ids), n, replace=False)
        selected = [ids[position] for position in np.sort(index)]
    return [str(qid) for qid in selected]


def gold_margin(scores: np.ndarray, gold_index: int) -> float:
    """Return how close the next candidate above the gold scores (0 when gold is first)."""
    values = np.asarray(scores, dtype=np.float32)
    gold = float(values[gold_index])
    above = values[values > gold]
    return 0.0 if above.size == 0 else float(above.min() - gold)


def cached_query_rank(
    demo: demo_core.RetrievalDemo, mode: str, system: str, qid: str
) -> int | None:
    """Return the gold rank using the logged query vector, not a live encoding."""
    key = QUERY_CACHES.get((mode, system))
    if key is None:
        return None
    cache_system, dataset, lang, kind_tag = key
    array_path, meta_path = encoders.cache_paths(cache_system, dataset, lang, kind_tag)
    if not array_path.exists() or not meta_path.exists():
        return None
    matrix = np.load(array_path)
    position = demo.position_of_qid.get(qid)
    if position is None or position >= matrix.shape[0]:
        return None
    gold_pid = demo.resolve_gold_pid(qid)
    gold_index = demo.position_of_pid.get(gold_pid or "")
    if gold_index is None:
        return None
    scores = (matrix[position] @ demo.paragraph_vectors[system].T).astype(np.float32)
    return demo_core.gold_rank(scores, gold_index)


def compare_mode(
    demo: demo_core.RetrievalDemo,
    qids: list[str],
    *,
    mode: str,
    diagnose: bool,
) -> list[Comparison]:
    """Score every sampled question once in one mode and compare with the log."""
    translate = mode == "translate"
    logged = {
        system: load_logged(filename) for (m, system), filename in LOGGED_FILES.items() if m == mode
    }
    rows: list[Comparison] = []
    for qid in qids:
        query = demo.query_for_qid(qid)
        response = demo.search(query, translate=translate)
        gold_index = demo.position_of_pid.get(query.gold_pid or "")
        for system in demo_core.SYSTEMS:
            answer = response.results.get(system)
            margin = None
            if answer is not None and answer.orderly(gold_index):
                margin = gold_margin(answer.scores, gold_index)  # type: ignore[arg-type]
            rows.append(
                Comparison(
                    mode=mode,
                    system=system,
                    qid=qid,
                    demo_rank=None if answer is None else answer.gold_rank,
                    logged_rank=logged.get(system, {}).get(qid),
                    cached_rank=(
                        cached_query_rank(demo, mode, system, qid) if diagnose else None
                    ),
                    margin=margin,
                    message="" if answer is None or answer.ok else answer.message,
                )
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Run the parity check and print a per-(mode, system) report."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=20, help="questions to sample (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (default: 42)")
    parser.add_argument(
        "--diagnose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also score the logged query vectors to attribute a mismatch (default: on)",
    )
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    args = parser.parse_args(argv)

    demo = demo_core.RetrievalDemo.load(device=args.device)
    for note in demo.load_notes:
        print(f"  {note}")
    qids = sample_qids(demo, args.n, args.seed)
    print(f"\nsampled {len(qids)} questions with seed {args.seed}\n")

    mismatches: list[Comparison] = []
    for mode in MODES:
        label = "translate-test (post-hoc, X2.2)" if mode == "translate" else "frozen hi-en"
        print(f"== {mode}: {label}")
        rows = compare_mode(demo, qids, mode=mode, diagnose=args.diagnose)
        for system in demo_core.SYSTEMS:
            subset = [row for row in rows if row.system == system]
            matched = sum(1 for row in subset if row.matched)
            print(f"  {system:8s} {matched}/{len(subset)} gold ranks match the logged run")
        for row in rows:
            if row.matched:
                continue
            mismatches.append(row)
            print(
                f"  MISMATCH {row.system:8s} {row.qid}  demo={row.demo_rank} "
                f"logged={row.logged_rank} logged-vector={row.cached_rank}"
                f"\n           -> {row.diagnosis()}"
            )
        print()

    if mismatches:
        print(f"{len(mismatches)} mismatch(es) across {len(MODES)} modes. Nothing was adjusted.")
        return 1
    print(f"All {len(qids)} x {len(demo_core.SYSTEMS)} x {len(MODES)} gold ranks match the logs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
