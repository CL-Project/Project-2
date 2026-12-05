"""S44 preparation: build the labelling worklist and the overlap sheets.

The taxonomy **labels** are human-owned (``AGENTS.md`` §3): this script only
prepares the files a human fills in. It never assigns a category.

It reads the raw S43 failure samples in ``analysis/taxonomy/`` and writes:

* ``overlap_labels.csv`` — the 20 shared overlap items in **long** format, two
  rows per item (one per annotator), so both annotators label the same items
  independently before discussing them, and a Cohen's kappa can be computed.
* ``labelling_worklist.csv`` — the remaining unique failures, with empty label
  columns, for the two annotators to split.

Both carry the twelve-category codebook in a companion ``CODEBOOK.md`` (read it
first). Run :mod:`analysis.a8_taxonomy` after labelling to aggregate.

Usage::

    uv run python analysis/s44_taxonomy_prep.py
    uv run python analysis/s44_taxonomy_prep.py --annotators alice bob
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

TAXONOMY_DIR = REPO_ROOT / "analysis" / "taxonomy"
LABEL_COLUMNS = ["primary_label", "secondary_label", "notes", "annotator"]
DEFAULT_ANNOTATORS = ("A", "B")


def load_failures(directory: Path) -> pd.DataFrame:
    """Concatenate every ``failures_*.csv`` into one frame."""
    paths = sorted(directory.glob("failures_*.csv"))
    if not paths:
        raise SystemExit(
            f"no failures_*.csv in {directory}; run analysis/s43_failure_sample.py first"
        )
    frames = []
    for path in paths:
        frame = pd.read_csv(path, keep_default_na=False)
        missing = [column for column in LABEL_COLUMNS if column not in frame.columns]
        if missing:
            raise SystemExit(f"{path}: missing label columns {missing}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def split_overlap_and_rest(failures: pd.DataFrame, overlap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(overlap_items, remaining_items)`` as unique (task, item_id) frames.

    The overlap set is keyed by ``(task, item_id)``; the remaining worklist is the
    union of all failures minus the overlap, so no item is both in the shared set
    and in the split, and no failure is dropped.
    """
    key = ["task", "item_id"]
    overlap_keys = overlap[key].drop_duplicates()
    union = failures.drop_duplicates(key)
    remaining = union.merge(overlap_keys, on=key, how="left", indicator=True)
    remaining = remaining[remaining["_merge"] == "left_only"].drop(columns=["_merge"])
    overlap_items = union.merge(overlap_keys, on=key, how="inner")
    return overlap_items, remaining


def long_overlap(overlap_items: pd.DataFrame, annotators: tuple[str, ...]) -> pd.DataFrame:
    """Return the overlap items in long format, one block per annotator, empty labels."""
    blocks = []
    for annotator in annotators:
        block = overlap_items.copy()
        for column in LABEL_COLUMNS:
            block[column] = ""
        block["annotator"] = annotator
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """Write the overlap sheets and the split worklist; assign no labels."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--taxonomy-dir", type=Path, default=TAXONOMY_DIR)
    parser.add_argument("--annotators", nargs="+", default=list(DEFAULT_ANNOTATORS))
    args = parser.parse_args(argv)

    directory = args.taxonomy_dir
    failures = load_failures(directory)
    overlap_path = directory / "overlap_for_kappa.csv"
    if not overlap_path.exists():
        raise SystemExit(
            f"{overlap_path} is missing; run analysis/s43_failure_sample.py first"
        )
    overlap = pd.read_csv(overlap_path, keep_default_na=False)

    overlap_items, remaining = split_overlap_and_rest(failures, overlap)

    labels = long_overlap(overlap_items, tuple(args.annotators))
    labels_path = directory / "overlap_labels.csv"
    labels.to_csv(labels_path, index=False)
    print(f"wrote {labels_path} ({len(labels)} rows: {len(overlap_items)} items x {len(args.annotators)} annotators)")

    worklist = remaining.copy()
    for column in LABEL_COLUMNS:
        worklist[column] = ""
    worklist_path = directory / "labelling_worklist.csv"
    worklist.to_csv(worklist_path, index=False)
    print(f"wrote {worklist_path} ({len(worklist)} unique failures to split between annotators)")

    print("\nOverlap items per task:")
    print(overlap_items.groupby("task").size().to_string())
    print("\nWorklist items per task:")
    print(worklist.groupby("task").size().to_string())
    print(
        "\nNext (human, PLAN S44): read CODEBOOK.md, label overlap_labels.csv independently,\n"
        "run a8_taxonomy.py for kappa, then split labelling_worklist.csv and label it."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
