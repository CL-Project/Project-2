"""Validate the manual taxonomy labels before aggregation (S44).

Run this after labelling: it rejects a primary/secondary category that is not one
of the twelve in the codebook, flags empty annotator fields, and reports how many
rows are still unlabelled. It does not label anything; it only checks what the
humans wrote.

Categories must be written exactly as in ``analysis/taxonomy/CODEBOOK.md`` (the
strings in :data:`analysis.a8_taxonomy.CATEGORIES`).

Usage::

    uv run python analysis/taxonomy/validate_labels.py
    uv run python analysis/taxonomy/validate_labels.py --files analysis/taxonomy/labelling_worklist.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.a8_taxonomy import CATEGORIES  # noqa: E402

TAXONOMY_DIR = REPO_ROOT / "analysis" / "taxonomy"


def validate_frame(path: Path) -> list[str]:
    """Return a list of problems with one labelled file (empty means it is fine)."""
    frame = pd.read_csv(path, keep_default_na=False)
    problems: list[str] = []
    for column in ("primary_label", "secondary_label", "notes", "annotator"):
        if column not in frame.columns:
            return [f"{path.name}: missing column {column!r}"]
    for index, row in frame.iterrows():
        row_id = f"{path.name}:{index}"
        primary = str(row["primary_label"]).strip()
        secondary = str(row["secondary_label"]).strip()
        if primary and primary not in CATEGORIES:
            problems.append(f"{row_id}: primary {primary!r} not in codebook")
        if secondary and secondary not in CATEGORIES:
            problems.append(f"{row_id}: secondary {secondary!r} not in codebook")
        if primary and not str(row["annotator"]).strip():
            problems.append(f"{row_id}: labelled but annotator is empty")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Report per-file label problems and completeness; exit non-zero on a defect."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=None,
        help="specific files to check (default: every labelled file in the taxonomy dir)",
    )
    args = parser.parse_args(argv)

    if args.files:
        paths = list(args.files)
    else:
        paths = [
            path
            for path in sorted(TAXONOMY_DIR.glob("*.csv"))
            if path.name.startswith(("overlap_labels", "labelling_worklist", "failures_"))
        ]
    if not paths:
        raise SystemExit(f"no label files found in {TAXONOMY_DIR}")

    all_problems: list[str] = []
    total = labelled = 0
    for path in paths:
        frame = pd.read_csv(path, keep_default_na=False)
        n = len(frame)
        done = int((frame["primary_label"].astype(str).str.strip() != "").sum()) if "primary_label" in frame else 0
        total += n
        labelled += done
        problems = validate_frame(path)
        all_problems.extend(problems)
        status = "OK" if not problems else f"{len(problems)} problems"
        print(f"{path.name}: {done}/{n} labelled ({status})")

    print(f"\ntotal: {labelled}/{total} labelled")
    if all_problems:
        print("\nproblems:")
        for problem in all_problems:
            print(f"  {problem}")
        print(f"\n{len(all_problems)} problem(s); fix them before aggregating with a8_taxonomy.py.")
        return 1
    if labelled == 0:
        print("no row is labelled yet; nothing to validate beyond the schema.")
        return 0
    print("all labels are valid codebook categories.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
