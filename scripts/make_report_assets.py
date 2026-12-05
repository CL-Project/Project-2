"""S46: regenerate the tables and figures the report uses.

The report must never contain a number that this script (or an analysis script)
did not produce.  This step reads ``results/`` and writes LaTeX tables and PDF
figures into ``report/assets/``.  It changes no result; it only formats the ones
that exist.

Generated assets
----------------
* ``main_results.tex`` — systems x tasks, top-1 metric and MRR with 95% CIs;
* ``t1_table.tex``, ``t2_table.tex``, ``t3_table.tex`` — per-task tables;
* ``gaps_table.tex`` — the H1 gap table and its verdict;
* ``hypotheses_table.tex`` — the H1/H2/H3 verdict table (drafts clearly marked);
* figures: the gap-by-granularity, frequency-bin and shuffle plots already in
  ``results/plots/`` are copied next to the tables as PDFs.

Usage::

    uv run python scripts/make_report_assets.py
    uv run python scripts/make_report_assets.py --output-dir report/assets
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "results" / "results.csv"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
PLOT_DIR = REPO_ROOT / "results" / "plots"
DEFAULT_OUTPUT = REPO_ROOT / "report" / "assets"

SYSTEM_ORDER = ["bm25", "bm25_mt", "w2v", "ft", "ft_ref", "labse", "me5", "muril"]
SYSTEM_LABELS = {
    "bm25": "BM25",
    "bm25_mt": "BM25+MT",
    "w2v": "Word2Vec",
    "ft": "fastText",
    "ft_ref": r"fastText (ref)",
    "labse": "LaBSE",
    "me5": "mE5",
    "muril": "MuRIL",
}

TASK_TABLES = {
    "t1": {
        "task": "t1_bli",
        "title": "T1 bilingual lexicon induction (P@1)",
        "metrics": ["P@1", "P@5"],
        "settings": ["hi-en", "en-hi", "hi-en_cvfreq"],
        "label": "MUSE, common query set, CSLS $k{=}10$",
        "ref": "tab:t1",
    },
    "t2": {
        "task": "t2_flores",
        "title": "T2 parallel sentence retrieval",
        "metrics": ["Acc@1", "MRR"],
        "settings": ["hi-en", "en-hi"],
        "label": "FLORES-200, 2,009 pairs, cosine",
        "ref": "tab:t2",
    },
    "t3": {
        "task": "t3_xquad",
        "title": "T3 question to paragraph retrieval (Recall@1)",
        "metrics": ["Recall@1", "MRR"],
        "settings": ["hi-en", "hi-hi", "en-hi", "en-en"],
        "label": "XQuAD, 10,240 paragraphs",
        "ref": "tab:t3",
    },
}


def load_results(path: Path) -> pd.DataFrame:
    """Read ``results.csv`` with numeric columns coerced."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ("value", "ci_low", "ci_high", "n_items"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def latest(frame: pd.DataFrame, task: str, system: str, setting: str, metric: str) -> pd.Series | None:
    """Return the most recently logged row for one cell, or ``None``."""
    match = frame[
        (frame["task"] == task)
        & (frame["system"] == system)
        & (frame["setting"] == setting)
        & (frame["metric"] == metric)
    ]
    if match.empty:
        return None
    return match.iloc[-1]


def fmt_cell(row: pd.Series | None) -> str:
    """Format a value with its CI for LaTeX; ``--`` when missing."""
    if row is None:
        return "--"
    value = float(row["value"])
    if pd.isna(row["ci_low"]) or pd.isna(row["ci_high"]):
        return f"{value:.3f}"
    return f"{value:.3f} [{float(row['ci_low']):.3f}, {float(row['ci_high']):.3f}]"


def systems_present(frame: pd.DataFrame, task: str, setting: str) -> list[str]:
    """Return the systems with a row for this task and setting, in canonical order."""
    present = set(frame[(frame["task"] == task) & (frame["setting"] == setting)]["system"])
    return [system for system in SYSTEM_ORDER if system in present]


def task_table(frame: pd.DataFrame, spec: dict) -> str:
    """Return one LaTeX table for a task."""
    settings = spec["settings"]
    metrics = spec["metrics"]
    header = " & ".join(["System"] + [f"{setting} {metric}" for setting in settings for metric in metrics])
    n_columns = 1 + len(settings) * len(metrics)
    column_spec = "@{}l" + "c" * (n_columns - 1) + "@{}"
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{{column_spec}}}",
        "\\toprule",
        header + " \\\\",
        "\\midrule",
    ]
    systems = []
    for setting in settings:
        systems.extend(systems_present(frame, spec["task"], setting))
    seen = []
    for system in SYSTEM_ORDER:
        if system in systems and system not in seen:
            seen.append(system)
    for system in seen:
        cells = [SYSTEM_LABELS.get(system, system)]
        for setting in settings:
            for metric in metrics:
                cells.append(fmt_cell(latest(frame, spec["task"], system, setting, metric)))
        lines.append(" & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\caption{{{spec['title']}. {spec['label']}. Intervals are 95\\% percentile bootstrap over queries.}}",
        f"\\label{{{spec['ref']}}}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def gaps_table() -> str | None:
    """Return a LaTeX table of the H1 gap by granularity, if the CSV exists."""
    path = ANALYSIS_DIR / "gaps.csv"
    if not path.exists():
        return None
    gaps = pd.read_csv(path)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{@{}lllrr@{}}",
        "\\toprule",
        "Task & best pretrained & best static & top-1 gap & 95\\% CI \\\\",
        "\\midrule",
    ]
    for _, row in gaps.iterrows():
        lines.append(
            f"{row['task']} & {SYSTEM_LABELS.get(row['best_pretrained'], row['best_pretrained'])} & "
            f"{SYSTEM_LABELS.get(row['best_static'], row['best_static'])} & "
            f"{float(row['gap']):+.3f} & [{float(row['ci_low']):+.3f}, {float(row['ci_high']):+.3f}] \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{The H1 gap between the best pretrained and best static system by granularity "
        "(D07 selection). Adjacent differences are reported in the analysis CSV.}",
        "\\label{tab:gaps}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def hypotheses_table() -> str | None:
    """Return a LaTeX table of the hypothesis verdicts (drafts marked).

    The hypothesis CSV can come from either S34 (an H1-only draft with a
    ``detail`` column) or S41 (the full table with a ``claim`` column), so the
    claim text is read when present and the hypothesis id is used otherwise.
    """
    path = ANALYSIS_DIR / "hypotheses.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, keep_default_na=False)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{@{}lp{0.62\\textwidth}@{}}",
        "\\toprule",
        "Hypothesis & Verdict (draft; human-approved wording pending) \\\\",
        "\\midrule",
    ]
    for _, row in table.iterrows():
        verdict = str(row["verdict"]).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
        if "claim" in row and str(row["claim"]).strip():
            prefix = str(row["claim"]).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&") + ": "
        else:
            prefix = ""
        lines.append(f"{row['hypothesis']} & {prefix}\\textbf{{{verdict}}} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Hypothesis verdicts under the pre-registered rules. Verdict strings are drafts "
        "pending human approval of the wording.}",
        "\\label{tab:hypotheses}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def taxonomy_table() -> str | None:
    """Return a LaTeX table of failure-category counts per system and task."""
    path = ANALYSIS_DIR / "taxonomy_counts.csv"
    if not path.exists():
        return None
    counts = pd.read_csv(path)
    if counts.empty or "count" not in counts.columns:
        return None
    pivot = counts.pivot_table(index="category", columns=["task", "system"], values="count", fill_value=0)
    pivot = pivot[pivot.sum(axis=1) > 0]
    if pivot.empty:
        return None
    columns = list(pivot.columns)
    header = "Category & " + " & ".join(f"{task.split('_')[0]} {system}" for task, system in columns) + " \\\\"
    column_spec = "@{}l" + "r" * len(columns) + "@{}"
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{" + column_spec + "}",
        "\\toprule",
        header,
        "\\midrule",
    ]
    for category, row in pivot.iterrows():
        cells = [str(category)] + [str(int(value)) for value in row.to_numpy()]
        lines.append(" & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Sampled top-1 failures by primary category. Automated labels over the "
        "fixed codebook; see the text for the reproducibility caveat.}",
        "\\label{tab:taxonomy}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def copy_figures(output: Path) -> list[str]:
    """Copy the PDF plots the report includes; return the names copied."""
    copied = []
    wanted = [
        "gap_by_granularity.pdf",
        "a2_frequency_bins.pdf",
        "shuffle_drop_t2_flores.pdf",
        "shuffle_drop_t3_xquad.pdf",
        "taxonomy_distribution.pdf",
    ]
    for name in wanted:
        source = PLOT_DIR / name
        if source.exists():
            shutil.copyfile(source, output / name)
            copied.append(name)
    return copied


def main(argv: list[str] | None = None) -> int:
    """Write the report assets and print what was produced."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    if not args.results.exists():
        raise SystemExit(f"{args.results} does not exist; run an evaluation first")
    frame = load_results(args.results)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for key, spec in TASK_TABLES.items():
        text = task_table(frame, spec)
        path = args.output_dir / f"{key}_table.tex"
        path.write_text(text, encoding="utf-8")
        written.append(path.name)

    gaps = gaps_table()
    if gaps:
        (args.output_dir / "gaps_table.tex").write_text(gaps, encoding="utf-8")
        written.append("gaps_table.tex")

    hypotheses = hypotheses_table()
    if hypotheses:
        (args.output_dir / "hypotheses_table.tex").write_text(hypotheses, encoding="utf-8")
        written.append("hypotheses_table.tex")

    taxonomy = taxonomy_table()
    if taxonomy:
        (args.output_dir / "taxonomy_table.tex").write_text(taxonomy, encoding="utf-8")
        written.append("taxonomy_table.tex")

    copied = copy_figures(args.output_dir)
    print(f"wrote {args.output_dir}:")
    for name in written:
        print(f"  table   {name}")
    for name in copied:
        print(f"  figure  {name}")
    if not copied:
        print("  (no plots found yet; run the analysis scripts to generate them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
