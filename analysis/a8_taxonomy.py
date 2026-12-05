"""S45: aggregate the manual failure taxonomy.

The taxonomy labels are human-owned (``AGENTS.md`` §3): this script never
invents, guesses or fills a label.  It reads the labelled failure files that S44
produces and reports what the labels say, or, when they are still empty, says so
plainly and lists the unlabelled rows rather than producing an empty figure that
could be mistaken for a result.

What it computes when labels exist:

* **Cohen's kappa** on the shared overlap file (``overlap_for_kappa.csv``), using
  the two annotators' primary labels;
* **category counts** per system and per task over the twelve categories;
* a **stacked-bar figure** of the category distribution;
* an **exemplar table** of two or three failures per major category
  (Hindi, gold, retrieved) for the report.

Agreement is reported honestly even when it is low.  The codebook is fixed in
PLAN S44; any change is recorded in ``docs/DECISIONS.md`` by a human, not here.

Usage::

    uv run python analysis/a8_taxonomy.py
    uv run python analysis/a8_taxonomy.py --taxonomy-dir analysis/taxonomy
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

TAXONOMY_DIR = REPO_ROOT / "analysis" / "taxonomy"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
PLOT_DIR = REPO_ROOT / "results" / "plots"
DEFAULT_KAPPA = ANALYSIS_DIR / "taxonomy_kappa.csv"
DEFAULT_COUNTS = ANALYSIS_DIR / "taxonomy_counts.csv"
DEFAULT_EXEMPLARS = ANALYSIS_DIR / "taxonomy_exemplars.csv"

# The fixed codebook (PLAN S44).  Order is the category id used in the CSVs.
CATEGORIES = (
    "inflection/morphology",
    "polysemy/sense ambiguity",
    "named entity or transliteration",
    "vocabulary layer mismatch",
    "multiword expression, light verb or idiom",
    "numbers, dates or units",
    "word order or syntactic divergence",
    "short or low-content sentence",
    "translation divergence",
    "distractor near-duplicate or topical confusion",
    "truncation",
    "other",
)
CATEGORY_INDEX = {name: index for index, name in enumerate(CATEGORIES)}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Return Cohen's kappa for two aligned label sequences.

    Chance agreement uses the product of the observed marginals.  Identical
    sequences of one constant label give 1.0 only if they agree perfectly; the
    degenerate case where chance agreement is 1.0 (one label always chosen by
    both) is reported as 1.0 when they agree and 0.0 otherwise, which is the
    honest reading of "no variance to explain".
    """
    if len(a) != len(b):
        raise ValueError("label sequences must be aligned")
    if not a:
        raise ValueError("no items to compare")
    n = len(a)
    labels = sorted(set(a) | set(b))
    observed = sum(1 for left, right in zip(a, b) if left == right) / n
    p_left = {label: a.count(label) / n for label in labels}
    p_right = {label: b.count(label) / n for label in labels}
    chance = sum(p_left[label] * p_right[label] for label in labels)
    if chance >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - chance) / (1.0 - chance)


def load_labelled(path: Path) -> pd.DataFrame:
    """Read one labelled failure file, requiring the label columns to exist."""
    frame = pd.read_csv(path, keep_default_na=False)
    for column in ("primary_label", "secondary_label", "notes", "annotator"):
        if column not in frame.columns:
            raise SystemExit(f"{path}: missing column {column!r}; was it exported by S43?")
    return frame


def kappa_from_overlap(path: Path) -> dict:
    """Return agreement statistics from the shared overlap file.

    The overlap file holds two annotators' labels for the same items.  If the
    file stores them in a single ``primary_label`` column (one row per annotator
    merged in), the two labels live in ``primary_label_x`` / ``primary_label_y``;
    this handles both shapes and reports which was used.
    """
    frame = pd.read_csv(path, keep_default_na=False)
    candidates = [("primary_label_x", "primary_label_y"), ("primary_label_left", "primary_label_right")]
    for left, right in candidates:
        if left in frame.columns and right in frame.columns:
            mask = (frame[left] != "") & (frame[right] != "")
            block = frame[mask]
            if block.empty:
                return {"n_items": 0, "kappa": None, "note": "no item labelled by both annotators"}
            return {
                "n_items": int(len(block)),
                "kappa": float(cohen_kappa(block[left].tolist(), block[right].tolist())),
                "columns": f"{left}/{right}",
            }
    # A long-format overlap file with two rows per item keyed by annotator.
    if {"item_id", "annotator", "primary_label"} <= set(frame.columns):
        pivot = frame[frame["primary_label"] != ""].pivot_table(
            index=["task", "item_id"], columns="annotator", values="primary_label", aggfunc="first"
        )
        if pivot.shape[1] >= 2:
            annotators = list(pivot.columns[:2])
            block = pivot.dropna(subset=annotators)
            if block.empty:
                return {"n_items": 0, "kappa": None, "note": "no item labelled by both annotators"}
            return {
                "n_items": int(len(block)),
                "kappa": float(cohen_kappa(block[annotators[0]].tolist(), block[annotators[1]].tolist())),
                "columns": f"long format {annotators[0]}/{annotators[1]}",
            }
    return {"n_items": 0, "kappa": None, "note": "overlap file has no two-annotator label columns"}


def category_counts(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return category counts per system and task over the labelled rows."""
    rows = []
    for key, frame in frames.items():
        labelled = frame[frame["primary_label"] != ""]
        if labelled.empty:
            continue
        for (task, system), block in labelled.groupby(["task", "system"]):
            counts = Counter(block["primary_label"])
            for category in CATEGORIES:
                rows.append(
                    {
                        "task": task,
                        "system": system,
                        "category": category,
                        "count": int(counts.get(category, 0)),
                        "n_labelled": int(len(block)),
                    }
                )
    return pd.DataFrame(rows)


def exemplars(frames: dict[str, pd.DataFrame], *, per_category: int = 3) -> pd.DataFrame:
    """Return a few labelled exemplars per major category for the report."""
    combined = pd.concat(frames.values(), ignore_index=True) if frames else pd.DataFrame()
    if combined.empty:
        return pd.DataFrame()
    labelled = combined[combined["primary_label"] != ""]
    rows = []
    for category in CATEGORIES:
        block = labelled[labelled["primary_label"] == category]
        for _, row in block.head(per_category).iterrows():
            rows.append(
                {
                    "category": category,
                    "task": row.get("task", ""),
                    "system": row.get("system", ""),
                    "query_hi": row.get("query_hi", ""),
                    "gold_en": row.get("gold_en", ""),
                    "retrieved_en": row.get("retrieved_en", ""),
                    "notes": row.get("notes", ""),
                }
            )
    return pd.DataFrame(rows)


def make_plot(counts: pd.DataFrame, path: Path) -> None:
    """Write the stacked-bar category figure (PDF and PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pivot = counts.pivot_table(index=["task", "system"], columns="category", values="count", fill_value=0)
    pivot = pivot.reindex(columns=[category for category in CATEGORIES if category in pivot.columns], fill_value=0)
    labels = [f"{task}\n{system}" for task, system in pivot.index]
    figure, axis = plt.subplots(figsize=(9.0, 4.2))
    bottom = np.zeros(len(pivot))
    for column in pivot.columns:
        values = pivot[column].to_numpy(dtype=float)
        axis.bar(range(len(pivot)), values, bottom=bottom, label=column)
        bottom += values
    axis.set_xticks(range(len(pivot)))
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("labelled failures")
    axis.set_title("Failure category distribution")
    axis.legend(fontsize=6, frameon=False, ncol=2)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Aggregate the labels if they exist; report what is still unlabelled otherwise."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--taxonomy-dir", type=Path, default=TAXONOMY_DIR)
    parser.add_argument("--kappa-output", type=Path, default=DEFAULT_KAPPA)
    parser.add_argument("--counts-output", type=Path, default=DEFAULT_COUNTS)
    parser.add_argument("--exemplars-output", type=Path, default=DEFAULT_EXEMPLARS)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    files = sorted(args.taxonomy_dir.glob("failures_*.csv")) if args.taxonomy_dir.exists() else []
    if not files:
        print(
            f"no failure files in {args.taxonomy_dir}. Run analysis/s43_failure_sample.py first,\n"
            "and have the humans label them (S44). Nothing is reported until labels exist."
        )
        return 0

    frames = {path.stem: load_labelled(path) for path in files}
    total_rows = sum(len(frame) for frame in frames.values())
    labelled_rows = sum(int((frame["primary_label"] != "").sum()) for frame in frames.values())
    print(f"{len(files)} failure files, {total_rows} rows, {labelled_rows} labelled")

    if labelled_rows == 0:
        print(
            "\nNo row carries a primary label yet. The taxonomy is human-owned (AGENTS.md §3);\n"
            "this script does not guess. Unlabelled files:\n  "
            + "\n  ".join(str(path) for path in files)
            + "\nRun S44 labelling, then re-run this step."
        )
        return 0

    # Prefer the labelled long-format overlap (overlap_labels.csv, two rows per
    # item keyed by annotator) produced by s44_taxonomy_prep.py; fall back to the
    # raw overlap_for_kappa.csv if the long file is absent.
    long_overlap = args.taxonomy_dir / "overlap_labels.csv"
    raw_overlap = args.taxonomy_dir / "overlap_for_kappa.csv"
    if long_overlap.exists():
        overlap_path = long_overlap
    else:
        overlap_path = raw_overlap
    kappa = (
        kappa_from_overlap(overlap_path)
        if overlap_path.exists()
        else {"n_items": 0, "kappa": None, "note": "overlap file absent"}
    )
    pd.DataFrame([kappa]).to_csv(args.kappa_output, index=False)
    print(f"wrote {args.kappa_output}: {kappa}")
    if kappa.get("kappa") is not None and kappa["kappa"] < 0.4:
        print("  note: agreement below 0.4 is reported honestly as low, not adjusted.")

    counts = category_counts(frames)
    counts.to_csv(args.counts_output, index=False)
    print(f"wrote {args.counts_output} ({len(counts)} rows)")

    ex = exemplars(frames)
    ex.to_csv(args.exemplars_output, index=False)
    print(f"wrote {args.exemplars_output} ({len(ex)} exemplars)")

    if not args.no_plot and not counts.empty:
        make_plot(counts, PLOT_DIR / "taxonomy_distribution")
        print(f"wrote {PLOT_DIR}/taxonomy_distribution.pdf and *.png")

    unlabelled = total_rows - labelled_rows
    if unlabelled:
        print(f"\n{unlabelled} rows are still unlabelled and are listed, not guessed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
