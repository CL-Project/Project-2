"""A3 (S40): the polysemy probe, scored qualitatively.

The probe set is human-authored and human-verified (``AGENTS.md`` §3): the file
``analysis/probe_set_polysemy.tsv`` holds Hindi sentences that settle the sense
of an ambiguous word, an English rendering with the *intended* sense
(``english_match``) and one with the *other* sense (``english_contrast``).  Only
rows whose ``status`` is ``verified`` are used by default; ``--include-draft``
scores the ``draft`` rows too and labels the output as a pipeline demonstration,
never as a result.

For each system and each verified row this script computes

    cos(hi_sentence, english_match)   vs   cos(hi_sentence, english_contrast)

and marks the item a **pass** when the match is closer than the contrast.  A
static system can only use the context words, because the ambiguous word's own
vector is shared across senses; a contextual encoder can in principle use the
sentence.  That difference is the point of the probe.

The sample is small (about 40 sentences), so the output is reported
**qualitatively** with per-system pass counts and margins and **no confidence
intervals or significance claims** (PLAN S40, ``AGENTS.md`` §9.7).

The script validates the TSV first: every field present, the ambiguous word
occurs in ``hindi_sentence``, and ``status`` in {``draft``, ``verified``}.  A
failed validation stops the run instead of scoring a malformed probe.

Usage::

    uv run python analysis/a3_polysemy.py
    uv run python analysis/a3_polysemy.py --include-draft      # pipeline demo only
    uv run python analysis/a3_polysemy.py --write-draft-template  # propose draft rows
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.textproc import tokenize  # noqa: E402

PROBE_PATH = REPO_ROOT / "analysis" / "probe_set_polysemy.tsv"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_CSV = ANALYSIS_DIR / "polysemy.csv"
DEFAULT_TEX = ANALYSIS_DIR / "polysemy_table.tex"

SYSTEMS = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")
COLUMNS = (
    "id",
    "word",
    "word_romanized",
    "intended_sense",
    "hindi_sentence",
    "english_match",
    "english_contrast",
    "status",
    "annotator",
)
VALID_STATUS = ("draft", "verified")


def load_probe(path: Path = PROBE_PATH) -> pd.DataFrame:
    """Read the probe TSV and validate every row, raising on any defect."""
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [column for column in COLUMNS if column not in frame.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    frame = frame[list(COLUMNS)]

    problems = []
    for index, row in frame.iterrows():
        row_id = row["id"] or f"row{index}"
        for column in COLUMNS:
            if column == "annotator" and row["status"] == "draft":
                # A draft has no annotator yet; it must be filled before verifying.
                continue
            if not str(row[column]).strip():
                problems.append(f"{row_id}: empty {column}")
        if row["status"] not in VALID_STATUS:
            problems.append(f"{row_id}: status {row['status']!r} not in {VALID_STATUS}")
        word_tokens = set(tokenize(row["word"], "hi"))
        sentence_tokens = set(tokenize(row["hindi_sentence"], "hi"))
        if word_tokens and not word_tokens <= sentence_tokens:
            problems.append(f"{row_id}: word {row['word']!r} does not occur in its sentence")
        if row["english_match"].strip() == row["english_contrast"].strip():
            problems.append(f"{row_id}: match and contrast are identical")
    if problems:
        raise SystemExit("probe set is invalid:\n  " + "\n  ".join(problems))
    return frame


def load_run_eval():
    """Import ``scripts/run_eval.py`` to reuse its SIF and encoder helpers."""
    path = REPO_ROOT / "scripts" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval_helpers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def system_vectors(system: str, texts_hi: list[str], texts_en: list[str], *, helper) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(hi_vectors, en_vectors)`` aligned with the inputs, in one space."""
    if system in ("labse", "me5", "muril"):
        from src.embeddings import encoders

        hi = encoders.encode(system, texts_hi, "sentence", dataset="probe_polysemy", lang="hi")
        en = encoders.encode(system, texts_en, "sentence", dataset="probe_polysemy", lang="en")
        return np.asarray(hi), np.asarray(en)

    import argparse

    mapping, _ = helper.direction_mapping(
        argparse.Namespace(mapping_dir=None, static_root=None), system, "hi-en", "hi", "en"
    )
    hi, _ = helper.sif_matrix(system, "hi", texts_hi, mapping)
    en, _ = helper.sif_matrix(system, "en", texts_en, None)
    return np.asarray(hi), np.asarray(en)


def score_probe(frame: pd.DataFrame, *, helper, systems=SYSTEMS) -> pd.DataFrame:
    """Return one row per system per probe item with the margin and the verdict."""
    hi_texts = frame["hindi_sentence"].tolist()
    en_texts = frame["english_match"].tolist() + frame["english_contrast"].tolist()
    n = len(frame)

    rows = []
    for system in systems:
        hi_vectors, en_vectors = system_vectors(system, hi_texts, en_texts, helper=helper)
        match = en_vectors[:n]
        contrast = en_vectors[n:]
        cosine_match = np.sum(hi_vectors * match, axis=1)
        cosine_contrast = np.sum(hi_vectors * contrast, axis=1)
        margin = cosine_match - cosine_contrast
        for index, row in frame.iterrows():
            rows.append(
                {
                    "system": system,
                    "id": row["id"],
                    "word": row["word"],
                    "intended_sense": row["intended_sense"],
                    "status": row["status"],
                    "cos_match": float(cosine_match[index]),
                    "cos_contrast": float(cosine_contrast[index]),
                    "margin": float(margin[index]),
                    "passed": bool(margin[index] > 0),
                }
            )
    return pd.DataFrame(rows)


def summary_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Return per-system pass counts and mean margin (no CIs, small n)."""
    rows = []
    for system, block in scored.groupby("system", sort=False):
        rows.append(
            {
                "system": system,
                "n_items": len(block),
                "n_passed": int(block["passed"].sum()),
                "pass_rate": float(block["passed"].mean()),
                "mean_margin": float(block["margin"].mean()),
                "median_margin": float(block["margin"].median()),
            }
        )
    return pd.DataFrame(rows)


def write_latex(summary: pd.DataFrame, scored: pd.DataFrame, path: Path, *, include_draft: bool) -> None:
    """Write a small LaTeX table of the qualitative probe result."""
    caption = (
        "Polysemy probe: per-system pass counts (match closer than contrast). "
        "Small sample, reported qualitatively, no significance claims"
    )
    if include_draft:
        caption += "; rows include DRAFTS and are for pipeline demonstration only"
    lines = [
        "\\begin{tabular}{@{}lrrr@{}}",
        "\\toprule",
        "System & n & passed & mean margin \\\\",
        "\\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"{row['system']} & {int(row['n_items'])} & {int(row['n_passed'])} & "
            f"{row['mean_margin']:+.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    body = "\n".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"% Generated by analysis/a3_polysemy.py\n\\begin{{table}}[t]\n\\centering\\small\n{body}\n"
        f"\\caption{{{caption}.}}\n\\label{{tab:polysemy}}\n\\end{{table}}\n",
        encoding="utf-8",
    )


DRAFT_TEMPLATE = """\
id\tword\tword_romanized\tintended_sense\thindi_sentence\tenglish_match\tenglish_contrast\tstatus\tannotator
1\tकल\tkal\tyesterday\tमैं कल दिल्ली गया था।\tI went to Delhi yesterday.\tI will go to Delhi tomorrow.\tdraft\t
2\tकल\tkal\ttomorrow\tमैं कल दिल्ली जाऊँगा।\tI will go to Delhi tomorrow.\tI went to Delhi yesterday.\tdraft\t
3\tआम\taam\tmango\tउसने बाज़ार से मीठे आम खरीदे।\tShe bought sweet mangoes from the market.\tThis is a common everyday mistake.\tdraft\t
4\tआम\taam\tcommon\tयह एक आम बात है।\tThis is an ordinary matter.\tThere is a mango on the table.\tdraft\t
5\tसोना\tsoṇa\tgold\tमंदिर की छत पर सोना लगा है।\tThe temple roof is covered with gold.\tThe child has gone to sleep.\tdraft\t
6\tसोना\tsoṇa\tto sleep\tबच्चा अब सोना चाहता है।\tThe child wants to sleep now.\tThe necklace is made of gold.\tdraft\t
7\tबाल\tbaal\thair\tउसके बाल लंबे और काले हैं।\tHer hair is long and black.\tThe child is playing outside.\tdraft\t
8\tबाल\tbaal\tchild\tबाल बाहर खेल रहा है।\tThe child is playing outside.\tHer hair is long and black.\tdraft\t
9\tकर\tkar\ttax\tसरकार ने नया कर लगाया।\tThe government imposed a new tax.\tShe is doing the work.\tdraft\t
10\tकर\tkar\tto do (oblique stem)\tअपना काम कर और घर जा।\tDo your work and go home.\tThe government imposed a new tax.\tdraft\t
"""


def write_draft_template(path: Path) -> None:
    """Write a draft probe TSV for a Hindi speaker to extend and verify.

    These are illustrative candidates only.  They are marked ``draft`` and have
    an empty ``annotator``; a human must check the sense, the sentence and the
    two English renderings, then set ``status`` to ``verified``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DRAFT_TEMPLATE, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Validate the probe, score it, and write the per-item and summary tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", type=Path, default=PROBE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--latex", type=Path, default=DEFAULT_TEX)
    parser.add_argument(
        "--include-draft",
        action="store_true",
        help="also score status=draft rows (pipeline demonstration, not a result)",
    )
    parser.add_argument(
        "--write-draft-template",
        action="store_true",
        help="write illustrative draft rows to --probe (never marks them verified)",
    )
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    args = parser.parse_args(argv)

    if args.write_draft_template:
        write_draft_template(args.probe)
        print(f"wrote a draft template to {args.probe} (status=draft; a Hindi speaker must verify)")

    frame = load_probe(args.probe)
    verified = frame[frame["status"] == "verified"]
    selected = frame if args.include_draft else verified
    print(
        f"{len(frame)} probe rows: {len(verified)} verified, "
        f"{len(frame) - len(verified)} draft"
    )
    if selected.empty:
        print(
            "no verified rows yet; a human must verify the probe before it can be scored.\n"
            "Pipeline check: re-run with --include-draft to score the drafts (not a result)."
        )
        return 0

    helper = load_run_eval()
    scored = score_probe(selected, helper=helper, systems=args.systems)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(scored)} rows)")

    summary = summary_table(scored)
    if args.include_draft:
        summary.insert(0, "note", "includes_draft_rows_pipeline_demo_only")
    summary_path = args.output.with_name("polysemy_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"wrote {summary_path}")

    write_latex(summary, scored, args.latex, include_draft=args.include_draft)
    print(f"wrote {args.latex}")

    print("\n### Per-system pass rate (qualitative, no significance claims)")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
