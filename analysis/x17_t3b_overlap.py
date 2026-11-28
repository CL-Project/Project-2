"""X1.7: does the T3b MIRACL pool overlap the static training corpus?

``src/tasks/miracl.py`` samples the pool from the whole MIRACL-hi corpus with no
filtering against the Wikipedia ``train`` shard that ``w2v``/``ft`` were trained
on, so a pool passage can be (near-)verbatim training text.  The pretrained
encoders also saw Wikipedia, so this cannot be removed for them, but it must be
measured and stated rather than assumed.

Overlap is measured with 8-token shingles, the same rule as the T3 distractor
filter (S28): a passage is flagged when it shares any 8-token shingle with a
training sentence.  Two rates are reported, because they answer different
questions:

* **passage rate** — the fraction of pool passages that overlap, i.e. how much of
  the candidate pool is contaminated;
* **relevant rate** — the same restricted to judged-relevant passages, i.e. how
  much of the *score* could be inflated.

Usage::

    uv run python analysis/x17_t3b_overlap.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.tasks import miracl  # noqa: E402
from src.tasks.xquad import token_shingles  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
POOL_CACHE = REPO_ROOT / "data" / "vectors" / "miracl_pool.jsonl"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
SHINGLE = 8


def load_pool() -> dict:
    """Load the cached MIRACL pool (run ``run_eval.py --task t3b_miracl`` first)."""
    if not POOL_CACHE.exists():
        raise SystemExit(f"{POOL_CACHE} is missing; run a T3b evaluation first")
    return json.loads(POOL_CACHE.read_text(encoding="utf-8"))


def training_shingles(path: Path, *, shingle: int, limit: int | None = None) -> set[tuple[str, ...]]:
    """Return every ``shingle``-token shingle of the Hindi training sentences.

    ``limit`` truncates the corpus for a quick estimate; the full run is
    reported alongside it so a reader can see the estimate is converged.
    """
    shingles: set[tuple[str, ...]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            tokens = tokenize(line, "hi")
            if len(tokens) >= shingle:
                shingles |= token_shingles(tokens, shingle)
    return shingles


def overlap_rate(texts: list[str], reference: set[tuple[str, ...]], *, shingle: int) -> tuple[float, list[int]]:
    """Return the fraction of texts sharing a shingle and the overlapping indices."""
    hits = []
    for index, text in enumerate(texts):
        tokens = tokenize(text, "hi")
        if not tokens:
            continue
        if token_shingles(tokens, shingle) & reference:
            hits.append(index)
    return len(hits) / max(1, len(texts)), hits


def held_out_control(corpus: Path, reference: set[tuple[str, ...]], *, shingle: int, sample: int, seed: int) -> dict:
    """Overlap of **held-out** Wikipedia paragraphs with the training text.

    The 8-token shingle is the same rule for both sides, but two independent
    Wikipedia samples still share common phrases ("में से", years, names).  Without
    this control an overlap rate cannot be interpreted: the MIRACL rate only means
    something relative to what disjoint Wikipedia text scores.
    """
    import pandas as pd

    paragraphs = pd.read_csv(
        corpus,
        sep="\t",
        header=None,
        names=["shard", "article_id", "title", "para_idx", "text"],
        keep_default_na=False,
    )
    held_out = paragraphs[paragraphs["shard"] == "distractor"]["text"].tolist()
    if not held_out:
        return {"note": "no distractor-shard paragraphs available"}
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(held_out), size=min(sample, len(held_out)), replace=False)
    chosen = [held_out[index] for index in indices]
    rate, hits = overlap_rate(chosen, reference, shingle=shingle)
    return {
        "source": "distractor shard, disjoint by article id from train (D04)",
        "n_sampled": len(chosen),
        "overlap_rate": rate,
        "n_overlapping": len(hits),
    }


def main(argv: list[str] | None = None) -> int:
    """Measure the overlap of the pool, and of its relevant subset, with the training text."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shingle", type=int, default=SHINGLE)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training sentences")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--control-sample", type=int, default=2000, help="held-out paragraphs for the control")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    pool = load_pool()
    passages = pool["passage_texts"]
    gold = pool["gold_indices"]
    relevant = sorted({index for indices in gold for index in indices})
    print(f"pool: {len(passages)} passages, {len(relevant)} judged relevant, {len(gold)} queries")

    corpus = PROCESSED / "wiki.hi.sent.txt"
    if not corpus.exists():
        raise SystemExit(f"{corpus} is missing")
    reference = training_shingles(corpus, shingle=args.shingle, limit=args.limit)
    print(f"training shingles: {len(reference):,} distinct {args.shingle}-token shingles")

    passage_rate, passage_hits = overlap_rate(passages, reference, shingle=args.shingle)
    relevant_texts = [passages[index] for index in relevant]
    relevant_rate, relevant_hits = overlap_rate(relevant_texts, reference, shingle=args.shingle)
    print(f"passage rate  : {passage_rate:.4%} ({len(passage_hits)}/{len(passages)})")
    print(f"relevant rate : {relevant_rate:.4%} ({len(relevant_hits)}/{len(relevant_texts)})")

    paragraphs = PROCESSED / "wiki.hi.para.tsv"
    control = (
        held_out_control(paragraphs, reference, shingle=args.shingle, sample=args.control_sample, seed=args.seed)
        if paragraphs.exists()
        else {"note": f"{paragraphs} is missing"}
    )
    if "overlap_rate" in control:
        print(
            f"held-out control: {control['overlap_rate']:.4%} "
            f"({control['n_overlapping']}/{control['n_sampled']} distractor-shard paragraphs)"
        )

    result = {
        "shingle": args.shingle,
        "training_limit": args.limit,
        "n_training_shingles": len(reference),
        "n_passages": len(passages),
        "n_relevant": len(relevant_texts),
        "passage_overlap_rate": passage_rate,
        "n_passages_overlapping": len(passage_hits),
        "relevant_overlap_rate": relevant_rate,
        "n_relevant_overlapping": len(relevant_hits),
        "held_out_control": control,
        "explanation": (
            "A passage overlaps when it shares an 8-token shingle with any Hindi training "
            "sentence, the same rule as the S28 distractor filter. The relevant rate is the one "
            "that bounds score inflation; the passage rate is pool contamination."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "x17_t3b_overlap.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
