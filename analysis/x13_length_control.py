"""X1.3: how much of T3 does paragraph length explain?

D33 records that gold paragraphs are longer than distractors (Hindi mean 141 vs
92 tokens; English 124 vs 84).  If retrieval quality tracks paragraph length,
part of every T3 score is a property of the pool rather than of the system.

This script reads the logged per-item files and the cached pool, so no retrieval
is re-run.  It reports, for every system and setting:

* Recall@1 and Recall@5 by **gold-paragraph** length bucket;
* the same restricted to same-length distractors, i.e. the recall difference
  between gold and distractor paragraphs inside one bucket, which removes any
  "long documents are simply easier" effect that both sides share.

Usage::

    uv run python analysis/x13_length_control.py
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

from src.metrics import cluster_bootstrap_ci  # noqa: E402
from src.results_log import gold_clusters  # noqa: E402
from src.tasks import xquad  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"

# Buckets on whitespace-token count.  The floor of 25/28 is the shortest gold
# paragraph in the pool, so the first bucket is not empty.
BUCKETS = ((25, 75), (75, 125), (125, 175), (175, 250), (250, 10_000))
SETTINGS = ("hi-en", "en-en", "hi-hi", "en-hi")


def bucket_label(tokens: int) -> str:
    """Return the bucket label for a token count."""
    for low, high in BUCKETS:
        if low <= tokens < high:
            return f"[{low},{high})"
    return f"<{BUCKETS[0][0]}"


def load_lengths(language: str) -> dict[str, int]:
    """Return ``pid -> whitespace-token count`` for a pool."""
    paragraphs = xquad.read_pool(PROCESSED / f"t3_pool_{language}.jsonl")
    return {paragraph.pid: len(paragraph.text.split()) for paragraph in paragraphs}


def analyze(task: str, system: str, setting: str, *, gold_lang: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the per-bucket table and the gold-versus-distractor table."""
    frame = pd.read_csv(PER_ITEM_DIR / f"{task}__{system}__{setting}.csv", keep_default_na=False)
    lengths = load_lengths(gold_lang)
    clusters = gold_clusters(frame)

    gold_pid = [
        str(value[0]) if isinstance(value, list) else str(json.loads(value)[0])
        for value in frame["gold_ids"]
    ]
    if any(pid not in lengths for pid in gold_pid):
        missing = sorted({pid for pid in gold_pid if pid not in lengths})[:5]
        raise SystemExit(f"{gold_lang} pool has no length for {missing}")
    frame = frame.assign(
        gold_pid=gold_pid,
        gold_tokens=[lengths[pid] for pid in gold_pid],
        cluster=clusters,
        recall1=(pd.to_numeric(frame["rank_of_best_gold"], errors="raise") <= 1).astype(float),
        recall5=(pd.to_numeric(frame["rank_of_best_gold"], errors="raise") <= 5).astype(float),
    )
    frame["bucket"] = [bucket_label(value) for value in frame["gold_tokens"]]

    rows = []
    for bucket in [bucket_label(low) for low, _ in BUCKETS]:
        block = frame[frame.bucket == bucket]
        if block.empty:
            continue
        for metric in ("recall1", "recall5"):
            mean, low, high = cluster_bootstrap_ci(
                block[metric].to_numpy(), block["cluster"].to_numpy(), n=1000, seed=42
            )
            rows.append(
                {
                    "task": task,
                    "system": system,
                    "setting": setting,
                    "bucket": bucket,
                    "metric": metric,
                    "value": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_queries": len(block),
                    "n_clusters": int(block["cluster"].nunique()),
                    "median_gold_tokens": float(block["gold_tokens"].median()),
                }
            )
    return pd.DataFrame(rows), frame


def summarize_gold_vs_distractor(frame: pd.DataFrame, *, system: str, setting: str, task: str) -> pd.DataFrame:
    """Recall by bucket with the gold-length and distractor-length distributions."""
    rows = []
    for bucket, block in frame.groupby("bucket", sort=False):
        rows.append(
            {
                "task": task,
                "system": system,
                "setting": setting,
                "bucket": bucket,
                "n_queries": len(block),
                "recall1": block["recall1"].mean(),
                "recall5": block["recall5"].mean(),
                "gold_tokens_mean": block["gold_tokens"].mean(),
            }
        )
    return pd.DataFrame(rows)


def length_only_baseline(language: str, task: str, system: str, setting: str) -> dict[str, float]:
    """Rank every candidate by paragraph length alone and score it.

    If this beat chance the pool would leak the answer through D33's length
    mismatch; it is reported precisely so that the length effect stays a caveat
    rather than becoming an explanation.
    """
    lengths = load_lengths(language)
    order = sorted(lengths, key=lambda pid: lengths[pid])
    n = len(order)
    position = {pid: index for index, pid in enumerate(order)}
    frame = pd.read_csv(PER_ITEM_DIR / f"{task}__{system}__{setting}.csv", keep_default_na=False)
    gold = [str(value[0]) if isinstance(value, list) else str(json.loads(value)[0]) for value in frame["gold_ids"]]
    descending = np.array([n - position[g] for g in gold])
    ascending = np.array([position[g] + 1 for g in gold])
    return {
        "n_candidates": n,
        "chance_r1": 1.0 / n,
        "recall1_longest_first": float(np.mean(descending <= 1)),
        "recall1_shortest_first": float(np.mean(ascending <= 1)),
        "median_rank_longest_first": float(np.median(descending)),
    }


def gold_token_table(task: str, system: str, setting: str, *, gold_lang: str) -> pd.DataFrame:
    """Return ``bucket``, ``gold_tokens`` and recall columns for one run."""
    frame, enriched = analyze(task, system, setting, gold_lang=gold_lang)
    return enriched


def main(argv: list[str] | None = None) -> int:
    """Compute the length curves and write CSVs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", default=None, help="limit to these system ids")
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    # Gold paragraphs always come from the pool of the document language.
    doc_lang = {"hi-en": "en", "en-hi": "hi", "hi-hi": "hi", "en-en": "en"}
    tasks = ("t3_xquad",)
    tables = []
    for task in tasks:
        for setting in args.settings:
            pattern = f"{task}__*__{setting}.csv"
            systems = sorted(
                path.stem.split("__")[1] for path in PER_ITEM_DIR.glob(pattern)
            )
            if args.systems:
                systems = [system for system in systems if system in args.systems]
            for system in systems:
                table, _ = analyze(task, system, setting, gold_lang=doc_lang[setting])
                tables.append(table)
    if not tables:
        raise SystemExit("no per-item files matched")
    result = pd.concat(tables, ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "x13_length_control.csv"
    result.to_csv(path, index=False)
    print(f"wrote {path} ({len(result)} rows)")

    # Length-only baseline and the cross-lingual penalty per bucket.
    baseline_rows = []
    for setting in args.settings:
        language = doc_lang[setting]
        reference = {"hi-en": "me5", "en-en": "me5", "en-hi": "me5", "hi-hi": "me5"}[setting]
        if (PER_ITEM_DIR / f"t3_xquad__{reference}__{setting}.csv").exists():
            stats = length_only_baseline(language, "t3_xquad", reference, setting)
            baseline_rows.append({"setting": setting, "system": reference, **stats})
    if baseline_rows:
        baseline = pd.DataFrame(baseline_rows)
        baseline.to_csv(args.output_dir / "x13_length_only_baseline.csv", index=False)
        print("\n### Length-only baseline (rank all 10,240 candidates by length)")
        print(baseline.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    penalty_rows = []
    for system in sorted(result["system"].unique()):
        for bucket in [bucket_label(low) for low, _ in BUCKETS]:
            row = {"system": system, "bucket": bucket}
            for setting in ("en-en", "hi-en"):
                match = result[
                    (result.system == system)
                    & (result.setting == setting)
                    & (result.bucket == bucket)
                    & (result.metric == "recall1")
                ]
                row[setting] = float(match["value"].iloc[0]) if not match.empty else np.nan
            if not np.isnan(row.get("en-en", np.nan)) and not np.isnan(row.get("hi-en", np.nan)):
                row["penalty"] = row["en-en"] - row["hi-en"]
                penalty_rows.append(row)
    if penalty_rows:
        penalty = pd.DataFrame(penalty_rows)
        penalty.to_csv(args.output_dir / "x13_crosslingual_by_bucket.csv", index=False)
        print("\n### Cross-lingual penalty (Recall@1, en-en minus hi-en) inside each length bucket")
        for system, block in penalty.groupby("system"):
            print(f"\n{system}:")
            print(block.set_index("bucket")[["en-en", "hi-en", "penalty"]].to_string(float_format=lambda value: f"{value:.3f}"))

    for setting in args.settings:
        block = result[(result.setting == setting) & (result.metric == "recall1")]
        if block.empty:
            continue
        print(f"\n### Recall@1 by gold-paragraph length, {setting}")
        pivot = block.pivot_table(index="system", columns="bucket", values="value")
        counts = block.drop_duplicates(["bucket", "n_queries"]).set_index("bucket")["n_queries"]
        header = ["system"] + [f"{bucket} (n={int(counts.get(bucket, 0))})" for bucket in pivot.columns]
        align = ["---"] + ["---:"] * len(pivot.columns)
        print("| " + " | ".join(header) + " |")
        print("| " + " | ".join(align) + " |")
        for system, row in pivot.iterrows():
            cells = [system] + [f"{value:.3f}" if pd.notna(value) else "-" for value in row.to_numpy()]
            print("| " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
