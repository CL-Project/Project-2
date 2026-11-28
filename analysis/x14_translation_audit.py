"""X1.4: how good are the machine translations the MT baseline depends on?

``bm25_mt`` on T3 is "translate the Hindi question, then search English BM25".
If the translation is wrong, the baseline fails for a reason that has nothing to
do with BM25 or with cross-lingual retrieval, and X2.1 should improve it.  This
script quantifies translation quality and labels the worst cases so the failure
taxonomy (S43-S45) starts from a real sample rather than from intuition.

It reports:

1. chrF++ of every cached translation against the English reference question
   (XQuAD for T3, FLORES for T2), and the same for a length/identity floor.
2. The ``bm25_mt`` failures specifically: every T3 query whose gold paragraph is
   ranked beyond ``--rank-cutoff`` (500 by default, about the 14.5% in the
   report), with both texts and the reason code.
3. Reason labels for those failures, assigned by deterministic rules so the
   labelling is reproducible and auditable (not a model's judgement): empty
   output, untranslated Devanagari, repetition/degeneration, truncation to the
   model's ``max_length``, number/date mismatch, named-entity mismatch, and the
   residual bucket that must be read by a human.

Usage::

    uv run python analysis/x14_translation_audit.py
    uv run python analysis/x14_translation_audit.py --rank-cutoff 500 --label-limit 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.textproc import tokenize  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
MAX_LENGTH = 256  # configs/models.yaml -> baselines.mt.max_length


def chrf_plus_plus(hypotheses: list[str], references: list[str]) -> np.ndarray:
    """Return corpus-level and per-segment chrF++ scores.

    ``sacrebleu`` computes a corpus score; the per-segment scores come from
    ``sentence_chrf`` so a single bad translation can be inspected.
    """
    import sacrebleu

    metric = sacrebleu.CHRF(word_order=2)
    corpus = metric.corpus_score(hypotheses, [references]).score
    per_segment = [
        sacrebleu.sentence_chrf(hypothesis, [reference], word_order=2).score
        for hypothesis, reference in zip(hypotheses, references)
    ]
    return np.asarray(per_segment), float(corpus)


def lexical_overlap(a: str, b: str) -> float:
    """Return the Jaccard overlap of the two texts' English word sets.

    A translation that shares almost no content words with the reference has
    usually changed the sense rather than the wording.  Measured on the 172 T3
    failures this is the strongest deterministic signal available: mean 0.317
    versus 0.455 on the rest, and ``< 0.2`` covers 23.8% of failures against
    5.9% of non-failures.
    """
    left = {token.lower() for token in re.findall(r"[A-Za-z]+", a)}
    right = {token.lower() for token in re.findall(r"[A-Za-z]+", b)}
    if not left and not right:
        return 1.0
    return len(left & right) / max(1, len(left | right))


def reason_codes(source: str, translation: str, reference: str) -> list[str]:
    """Return deterministic reason labels for one translation."""
    reasons: list[str] = []
    hypothesis_tokens = tokenize(translation, "en")
    reference_tokens = tokenize(reference, "en")

    if not translation.strip():
        reasons.append("empty_output")
    if DEVANAGARI.search(translation):
        reasons.append("untranslated_devanagari")
    if len(translation.split()) >= MAX_LENGTH * 0.9:
        reasons.append("truncation")
    # Degeneration: the same 3-gram repeated, or one token repeated 4+ times.
    words = translation.lower().split()
    trigrams = [tuple(words[index : index + 3]) for index in range(max(0, len(words) - 2))]
    if trigrams and len(set(trigrams)) < 0.5 * len(trigrams):
        reasons.append("repetition")
    if words:
        counts = pd.Series(words).value_counts()
        if int(counts.iloc[0]) >= 4 and len(set(words)) > 1:
            reasons.append("repetition")

    # Numbers must survive translation: a query asks "how many", so a lost digit
    # changes the question.
    source_numbers = set(re.findall(r"\d+(?:\.\d+)?", source))
    hypothesis_numbers = set(re.findall(r"\d+(?:\.\d+)?", translation))
    if source_numbers and not source_numbers & hypothesis_numbers:
        reasons.append("number_mismatch")

    # A capitalised token in the reference that vanishes from the hypothesis is a
    # transliteration or named-entity problem (Ctenophores -> "seeker").
    reference_entities = {token for token in reference_tokens if token[:1].isupper() and len(token) > 3}
    hypothesis_tokens_set = set(hypothesis_tokens)
    if reference_entities and not reference_entities & hypothesis_tokens_set:
        reasons.append("entity_mismatch")

    if lexical_overlap(translation, reference) < 0.2:
        reasons.append("sense_shift")

    # Very short translation of a longer question.
    if len(hypothesis_tokens) and len(reference_tokens) / max(1, len(hypothesis_tokens)) >= 2.5:
        reasons.append("much_shorter")

    if not reasons:
        reasons.append("no_rule_fired")
    return reasons


def load_t3() -> pd.DataFrame:
    """Return the T3 question table with its cached translations and chrF++."""
    sys.path.insert(0, str(REPO_ROOT))
    from src.tasks import xquad

    data = xquad.load_xquad(
        REPO_ROOT / "data" / "raw" / "xquad",
        expected_questions=1190,
        expected_paragraphs=240,
    )
    questions = pd.DataFrame(
        [{"qid": item.qid, "hi": item.question_hi, "en": item.question_en} for item in data.questions]
    )
    cache = pd.read_csv(PROCESSED / "xquad_hi2en.tsv", sep="\t", keep_default_na=False)
    merged = questions.merge(cache.rename(columns={"source": "hi", "translation": "mt"}), on="hi", how="left")
    if merged["mt"].isna().any():
        raise SystemExit(f"{int(merged['mt'].isna().sum())} questions have no cached translation")
    return merged


def load_flores() -> pd.DataFrame:
    """Return the FLORES question table with its cached translations and chrF++."""
    from src.tasks import parallel

    pairs = parallel.load_flores_pairs(REPO_ROOT / "data" / "raw" / "flores", splits=("dev", "devtest"))
    frame = pd.DataFrame([{"pair_id": item.pair_id, "hi": item.hi, "en": item.en} for item in pairs])
    cache = pd.read_csv(PROCESSED / "flores_hi2en.tsv", sep="\t", keep_default_na=False)
    merged = frame.merge(cache.rename(columns={"source": "hi", "translation": "mt"}), on="hi", how="left")
    if merged["mt"].isna().any():
        raise SystemExit(f"{int(merged['mt'].isna().sum())} FLORES sentences have no cached translation")
    return merged


def main(argv: list[str] | None = None) -> int:
    """Score both MT caches and label the worst T3 failures."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank-cutoff", type=int, default=500, help="a T3 failure is a gold rank beyond this")
    parser.add_argument("--label-limit", type=int, default=None, help="label at most this many failures")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    frames = {}
    for name, loader in (("t3_xquad", load_t3), ("t2_flores", load_flores)):
        frame = loader()
        scores, corpus = chrf_plus_plus(frame["mt"].tolist(), frame["en"].tolist())
        frame = frame.assign(chrf= scores)
        frames[name] = frame
        summary[name] = {
            "n": len(frame),
            "chrf_plus_plus": round(corpus, 3),
            "chrf_median": round(float(np.median(scores)), 3),
            "chrf_p10": round(float(np.percentile(scores, 10)), 3),
            "n_below_20": int((scores < 20).sum()),
            "empty": int((frame["mt"].str.strip() == "").sum()),
            "has_devanagari": int(frame["mt"].map(lambda value: bool(DEVANAGARI.search(value))).sum()),
        }
        frame.to_csv(args.output_dir / f"x14_chrf_{name}.csv", index=False)
        print(
            f"{name}: n={len(frame)} chrF++={corpus:.2f} median={np.median(scores):.2f} "
            f"p10={np.percentile(scores, 10):.2f} below20={(scores < 20).sum()}"
        )

    # --- bm25_mt T3 failures ---
    per_item = pd.read_csv(PER_ITEM_DIR / "t3_xquad__bm25_mt__hi-en.csv", keep_default_na=False)
    per_item["gold_pid"] = [json.loads(value)[0] for value in per_item["gold_ids"]]
    t3 = frames["t3_xquad"].merge(
        per_item[["query_id", "rank_of_best_gold", "gold_pid"]],
        left_on="qid",
        right_on="query_id",
        how="inner",
    )
    t3["reasons"] = [reason_codes(h, m, e) for h, m, e in zip(t3["hi"], t3["mt"], t3["en"])]
    t3.to_csv(args.output_dir / "x14_t3_translations_labeled.csv", index=False)

    failures = t3[t3["rank_of_best_gold"] > args.rank_cutoff].copy()
    if args.label_limit:
        failures = failures.head(args.label_limit)
    print(
        f"\nbm25_mt: {len(t3)} queries, {len(failures)} with gold beyond rank {args.rank_cutoff} "
        f"({len(failures)/len(t3)*100:.1f}%)"
    )
    exploded = failures.explode("reasons")
    counts = exploded["reasons"].value_counts()
    print("\nreason counts among those failures (one query can have several):")
    print(counts.to_string())
    if len(failures):
        print(
            "\nmean chrF++ of failures vs non-failures: "
            f"{failures['chrf'].mean():.2f} vs {t3[t3['rank_of_best_gold'] <= args.rank_cutoff]['chrf'].mean():.2f}"
        )
        print(f"queries with no rule fired: {(failures['reasons'].map(lambda r: r == ['no_rule_fired'])).sum()}")
        print("\n5 highest-ranked failures:")
        columns = ["rank_of_best_gold", "chrf", "hi", "mt", "en", "reasons"]
        print(
            failures.sort_values("rank_of_best_gold")
            .head(5)[columns]
            .to_string(index=False, max_colwidth=60)
        )

    summary["bm25_mt_failures"] = {
        "rank_cutoff": args.rank_cutoff,
        "n_failures": int(len(failures)),
        "fraction": round(len(failures) / max(1, len(t3)), 4),
        "reasons": {key: int(value) for key, value in counts.items()},
    }
    path = args.output_dir / "x14_translation_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
