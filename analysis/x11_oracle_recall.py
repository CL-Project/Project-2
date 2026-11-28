"""X1.1: retrieval oracle and Recall@k from the existing per-item files.

The per-item files store ``rank_of_best_gold`` for every query, so the recall of
any system at any ``k`` -- and the *oracle*, the rank obtained by whichever
system found the gold paragraph best -- can be read off without re-running
retrieval.  The oracle is the ceiling that any fusion of these systems could
reach (X2.4); the best individual system's Recall@20 and Recall@50 are the
ceiling that any reranker over that first stage could reach (X4.1).

No score matrices are stored, so this script deliberately computes nothing about
fusion itself, only about ranks.

Usage::

    uv run python analysis/x11_oracle_recall.py
    uv run python analysis/x11_oracle_recall.py --systems me5 labse --output results/analysis/x11_oracle.csv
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

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "analysis" / "x11_oracle_recall.csv"

TASKS = {
    "t3_xquad": {
        "setting": "hi-en",
        "systems": ["me5", "bm25_mt", "labse", "w2v", "ft"],
    },
    "t3b_miracl": {
        "setting": "hi-hi",
        "systems": ["me5", "bm25", "labse", "w2v", "ft"],
    },
}
KS = (1, 5, 10, 20, 50, 100)


def load_ranks(task: str, setting: str, system: str) -> pd.Series:
    """Return ``query_id -> rank_of_best_gold`` for one logged run."""
    path = PER_ITEM_DIR / f"{task}__{system}__{setting}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    series = pd.Series(ranks.to_numpy(), index=frame["query_id"].astype(str), name=system)
    if not series.index.is_unique:
        raise SystemExit(f"{path} has duplicate query ids")
    return series


def aligned_ranks(task: str, setting: str, systems: list[str]) -> pd.DataFrame:
    """Return a ``queries x systems`` rank frame, asserting identical query sets."""
    columns = {system: load_ranks(task, setting, system) for system in systems}
    frame = pd.DataFrame(columns)
    if frame.isna().any().any():
        missing = {name: int(frame[name].isna().sum()) for name in frame if frame[name].isna().any()}
        raise SystemExit(f"{task}/{setting}: systems scored different query sets: {missing}")
    return frame


def recall_at(ranks: np.ndarray, k: int) -> float:
    """Fraction of queries whose best gold item is ranked at or above ``k``."""
    return float(np.mean(ranks <= k))


def summarize(task: str, setting: str, systems: list[str]) -> pd.DataFrame:
    """Return one row per (system, k) plus an ``oracle`` row set."""
    frame = aligned_ranks(task, setting, systems)
    rows = []
    for system in systems:
        ranks = frame[system].to_numpy(dtype=int)
        for k in KS:
            rows.append(
                {
                    "task": task,
                    "setting": setting,
                    "system": system,
                    "k": k,
                    "value": recall_at(ranks, k),
                    "n_items": len(ranks),
                    "n_candidates": int(
                        pd.read_csv(PER_ITEM_DIR / f"{task}__{system}__{setting}.csv", nrows=1)["n_candidates"][0]
                    ),
                }
            )
    oracle = frame.min(axis=1).to_numpy(dtype=int)
    for k in KS:
        rows.append(
            {
                "task": task,
                "setting": setting,
                "system": "oracle",
                "k": k,
                "value": recall_at(oracle, k),
                "n_items": len(oracle),
                "n_candidates": None,
            }
        )
    # How often is each system strictly better than all the others?  A per-query
    # tie has no winner, so ties are counted separately rather than credited to
    # whichever column happens to come first.
    values = frame.to_numpy(dtype=int)
    best = values.min(axis=1, keepdims=True)
    is_best = values == best
    n_best = is_best.sum(axis=1)
    for column, system in enumerate(frame.columns):
        strict = (n_best == 1) & is_best[:, column]
        rows.append(
            {
                "task": task,
                "setting": setting,
                "system": system,
                "k": "wins",
                "value": float(strict.mean()),
                "n_items": len(frame),
                "n_candidates": None,
            }
        )
    rows.append(
        {
            "task": task,
            "setting": setting,
            "system": "tie",
            "k": "wins",
            "value": float((n_best > 1).mean()),
            "n_items": len(frame),
            "n_candidates": None,
        }
    )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Compute the oracle and per-system recall curves and write a CSV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output CSV path")
    parser.add_argument(
        "--systems", nargs="+", default=None, help="override the system list (default: all five)"
    )
    args = parser.parse_args(argv)

    frames = []
    for task, spec in TASKS.items():
        systems = args.systems or spec["systems"]
        missing = [
            system
            for system in systems
            if not (PER_ITEM_DIR / f"{task}__{system}__{spec['setting']}.csv").exists()
        ]
        if missing:
            print(f"skipping {task}: no per-item file for {missing}", file=sys.stderr)
            continue
        frames.append(summarize(task, spec["setting"], list(systems)))

    if not frames:
        raise SystemExit("nothing to summarise")
    table = pd.concat(frames, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output}")

    for (task, _), block in table.groupby(["task", "setting"], sort=False):
        print(f"\n### {task} ({_})")
        header = ["system"] + [f"R@{k}" for k in KS] + ["wins"]
        align = ["---"] + ["---:"] * len(KS) + ["---:"]
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
        for system in block["system"].drop_duplicates():
            cells = [system]
            for k in KS:
                match = block[(block["system"] == system) & (block["k"] == k)]
                cells.append(f"{match['value'].iloc[0]:.3f}" if not match.empty else "-")
            wins = block[(block["system"] == system) & (block["k"] == "wins")]
            cells.append(f"{wins['value'].iloc[0]:.3f}" if not wins.empty else "-")
            lines.append("| " + " | ".join(cells) + " |")
        print("\n".join(lines))

    print("\n" + json.dumps({"n_rows": len(table), "ks": list(KS)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
