"""A7 (S42, optional): T3 hi-en accuracy by question type and length.

XQuAD questions differ in what they ask (a quantity, a date, a place, a person)
and in length.  Splitting T3 Recall@1 by the leading Hindi question word and by
a length bucket shows whether any system is systematically weak on a question
type, which feeds the failure taxonomy.

The question word is read from the Hindi question text (``क्या``, ``कब``,
``कहाँ``, ``कौन``, ``कितना``/``कितने``/``कितनी``, ...).  Questions whose first
token matches none of the listed words fall into ``other``; the mapping is in
``QUESTION_WORDS`` and is fixed here so the buckets are reproducible.

No retrieval is re-run: the buckets come from the XQuAD text and the metric from
the logged per-item files.

Usage::

    uv run python analysis/a7_query_type.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.metrics import bootstrap_ci  # noqa: E402
from src.tasks import xquad  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
XQUAD_DIR = REPO_ROOT / "data" / "raw" / "xquad"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_CSV = ANALYSIS_DIR / "a7_query_type.csv"

SYSTEMS = ("w2v", "ft", "ft_ref", "labse", "me5", "muril", "bm25_mt")
SETTING = "hi-en"
MIN_BUCKET = 30

# Hindi question word -> semantic type.  A question is labelled by the first of
# its tokens that appears as a key; multi-form entries map to one type.
QUESTION_WORDS = {
    "क्या": "yes/no or what",
    "कब": "time",
    "कहाँ": "place",
    "कहा": "place",
    "कौन": "person",
    "किसने": "person",
    "किसे": "person",
    "किसका": "person",
    "किसकी": "person",
    "किसके": "person",
    "कितना": "quantity",
    "कितने": "quantity",
    "कितनी": "quantity",
    "क्यों": "reason",
    "कैसे": "manner",
    "कौनसा": "which",
    "कौनसी": "which",
    "कौनसे": "which",
    "किस": "which",
}

LENGTH_BUCKETS = ((0, 8), (8, 12), (12, 16), (16, 10_000))


def question_type(text: str) -> str:
    """Return the semantic question type from the leading Hindi question word."""
    for token in tokenize(text, "hi"):
        if token in QUESTION_WORDS:
            return QUESTION_WORDS[token]
    return "other"


def length_bucket(length: int) -> str:
    """Return the length-bucket label for a token count."""
    for low, high in LENGTH_BUCKETS:
        if low <= length < high:
            return f"[{low},{high})"
    return f"<{LENGTH_BUCKETS[0][0]}"


def load_ranks(system: str) -> pd.Series:
    """Return ``qid -> rank_of_best_gold`` for one logged T3 run."""
    path = PER_ITEM_DIR / f"t3_xquad__{system}__{SETTING}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    return pd.Series(ranks.to_numpy(), index=frame["query_id"].astype(str))


def annotate_questions() -> pd.DataFrame:
    """Return ``qid -> {question_hi, qtype, n_tokens, length_bucket}``."""
    data = xquad.load_xquad(XQUAD_DIR, expected_questions=1190, expected_paragraphs=240)
    rows = []
    for question in data.questions:
        tokens = tokenize(question.question_hi, "hi")
        rows.append(
            {
                "qid": question.qid,
                "question_hi": question.question_hi,
                "qtype": question_type(question.question_hi),
                "n_tokens": len(tokens),
                "length_bucket": length_bucket(len(tokens)),
            }
        )
    return pd.DataFrame(rows)


def bucket_table(questions: pd.DataFrame, ranks: dict[str, pd.Series], *, n_boot: int, seed: int) -> pd.DataFrame:
    """Return Recall@1 per system per question-type and per length bucket."""
    rows = []
    for group, column in (("qtype", "qtype"), ("length", "length_bucket")):
        for value in questions[column].drop_duplicates():
            members = questions.loc[questions[column] == value, "qid"].tolist()
            if not members:
                continue
            for system, series in ranks.items():
                values = np.array([(series.get(qid, 10**9) <= 1) for qid in members], dtype=float)
                mean, low, high = bootstrap_ci(values, n=n_boot, seed=seed)
                rows.append(
                    {
                        "group": group,
                        "bucket": value,
                        "system": system,
                        "n_items": len(members),
                        "Recall@1": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "small_bucket": len(members) < MIN_BUCKET,
                    }
                )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Compute the per-question-type and per-length tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    questions = annotate_questions()
    ranks = {}
    for system in args.systems:
        path = PER_ITEM_DIR / f"t3_xquad__{system}__{SETTING}.csv"
        if path.exists():
            ranks[system] = load_ranks(system)
        else:
            print(f"skip {system}: no per-item file")
    if not ranks:
        raise SystemExit("no systems to score")

    table = bucket_table(questions, ranks, n_boot=args.n_boot, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    print("\n### Question-type distribution")
    print(questions["qtype"].value_counts().to_string())

    for group in ("qtype", "length"):
        block = table[table["group"] == group]
        print(f"\n### Recall@1 by {group} (T3 hi-en)")
        pivot = block.pivot_table(index="bucket", columns="system", values="Recall@1")
        counts = block.drop_duplicates("bucket").set_index("bucket")["n_items"]
        header = ["bucket (n)"] + list(pivot.columns)
        print("| " + " | ".join(header) + " |")
        print("| " + " | ".join(["---"] + ["---:"] * len(pivot.columns)) + " |")
        for bucket, row in pivot.iterrows():
            cells = [f"{bucket} ({int(counts.get(bucket, 0))})"] + [
                f"{value:.3f}" if pd.notna(value) else "-" for value in row.to_numpy()
            ]
            print("| " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
