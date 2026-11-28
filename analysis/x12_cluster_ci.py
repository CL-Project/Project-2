"""X1.2: recompute every T3 interval with the gold-paragraph cluster bootstrap.

T3 has 1,190 questions spread over 240 gold paragraphs, roughly five questions
per paragraph.  Resampling questions treats those five as independent, which
understates the interval.  This script re-derives the intervals from the logged
per-item files — no retrieval is re-run, so no point estimate can change — and
reports both units side by side.

Rows are appended to ``results/results.csv`` under the same system id but with
``setting`` suffixed ``_cicluster``, so the original question-level rows are
never overwritten and both versions stay available for the report.

Usage::

    uv run python analysis/x12_cluster_ci.py
    uv run python analysis/x12_cluster_ci.py --tasks t3_xquad --settings hi-en en-hi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import results_log  # noqa: E402
from src.metrics import bootstrap_ci, cluster_bootstrap_ci  # noqa: E402
from src.tasks import miracl, xquad  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_OUTPUT = ANALYSIS_DIR / "x12_cluster_ci.csv"

TASK_METRICS = {"t3_xquad": xquad.T3_METRICS, "t3b_miracl": None}
SETTING_SUFFIX = "_cicluster"


def locate(task: str) -> list[tuple[str, str]]:
    """Return ``(system, setting)`` for every logged per-item file of ``task``."""
    found = []
    for path in sorted(PER_ITEM_DIR.glob(f"{task}__*.csv")):
        stem = path.stem
        _, system, setting = stem.split("__", 2)
        if setting.endswith("_cicluster") or setting.endswith("_cos") or setting.endswith("_cov"):
            continue
        found.append((system, setting))
    return found


def score(frame: pd.DataFrame, task: str) -> dict[str, np.ndarray]:
    """Return the per-item score vectors for one task."""
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").to_numpy(dtype=np.int64)
    if task == "t3_xquad":
        return {
            "Recall@1": (ranks <= 1).astype(float),
            "Recall@5": (ranks <= 5).astype(float),
            "MRR": 1.0 / ranks,
        }
    return {
        "MRR@10": miracl.capped_reciprocal_rank(ranks, miracl.MRR_CUTOFF),
        "Recall@10": (ranks <= miracl.RECALL_CUTOFF).astype(float),
    }


def summarize(task: str, system: str, setting: str, *, n_boot: int, seed: int) -> list[dict]:
    """Return one row per metric with both interval widths."""
    path = PER_ITEM_DIR / f"{task}__{system}__{setting}.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    clusters = results_log.gold_clusters(frame)
    scores = score(frame, task)
    rows = []
    for metric, values in scores.items():
        mean, item_low, item_high = bootstrap_ci(values, n=n_boot, seed=seed)
        _, cluster_low, cluster_high = cluster_bootstrap_ci(values, clusters, n=n_boot, seed=seed)
        rows.append(
            {
                "task": task,
                "system": system,
                "setting": setting,
                "metric": metric,
                "value": mean,
                "item_ci_low": item_low,
                "item_ci_high": item_high,
                "item_ci_width": item_high - item_low,
                "cluster_ci_low": cluster_low,
                "cluster_ci_high": cluster_high,
                "cluster_ci_width": cluster_high - cluster_low,
                "n_items": len(frame),
                "n_clusters": int(len(np.unique(clusters))),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Recompute the intervals and append the cluster version to ``results.csv``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=sorted(TASK_METRICS), choices=sorted(TASK_METRICS))
    parser.add_argument("--systems", nargs="+", default=None, help="limit to these system ids")
    parser.add_argument("--settings", nargs="+", default=None, help="limit to these settings")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-log", action="store_true", help="compute the CSV only, do not append to results.csv")
    args = parser.parse_args(argv)

    rows: list[dict] = []
    for task in args.tasks:
        for system, setting in locate(task):
            if args.systems and system not in args.systems:
                continue
            if args.settings and setting not in args.settings:
                continue
            rows.extend(summarize(task, system, setting, n_boot=args.n_boot, seed=args.seed))

    if not rows:
        raise SystemExit("no per-item files matched")
    table = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    if not args.no_log:
        for row in rows:
            results_log.append_result(
                {
                    "system": row["system"],
                    "task": row["task"],
                    "setting": f"{row['setting']}{SETTING_SUFFIX}",
                    "metric": row["metric"],
                    "value": row["value"],
                    "ci_low": row["cluster_ci_low"],
                    "ci_high": row["cluster_ci_high"],
                    "n_items": row["n_items"],
                    "n_excluded": 0,
                    "notes": (
                        f"ci_unit=gold_paragraph n_clusters={row['n_clusters']} "
                        f"question_level_ci=[{row['item_ci_low']:.4f},{row['item_ci_high']:.4f}] "
                        f"backfilled_from=per_item"
                    ),
                }
            )
        print(f"appended {len(rows)} rows to results/results.csv under setting *{SETTING_SUFFIX}")

    width = table.assign(ratio=table.cluster_ci_width / table.item_ci_width.replace(0, np.nan))
    print(
        f"\nmedian cluster/item CI width ratio: {width['ratio'].median():.2f} "
        f"(min {width['ratio'].min():.2f}, max {width['ratio'].max():.2f})"
    )
    print(width.groupby("task")["ratio"].describe()[["count", "mean", "min", "max"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
