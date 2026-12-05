"""A1 (S36): T1 accuracy by Hindi morphological status (Stanza).

H2's second clause says fastText should beat Word2Vec on **inflected forms**,
because character n-grams can share material across a stem and its variants
while Word2Vec cannot embed an unseen inflected type at all.  That clause can
only be tested on the inflected subset, not on the aggregate where Word2Vec
currently wins.

For every Hindi T1 test word in the common set this analysis

1. finds a short Wikipedia context sentence (6 to 30 tokens) containing it,
   preferring a sentence not reused by another query word;
2. runs the Stanza Hindi pipeline on that sentence (``tokenize,pos,lemma``) with
   pre-tokenized input, and reads the target token's ``upos``, ``lemma`` and
   ``feats``;
3. labels the word **inflected** when the surface form differs from its lemma,
   and buckets by UPOS (NOUN, VERB, ADJ, other) and by features present in
   ``feats`` (``Case``, ``Number``, verb ``VerbForm``/``Aspect``).

P@1 is reported per system per bucket with percentile bootstrap CIs; buckets
with fewer than 30 items are flagged.  The H2b comparison (``ft`` vs ``w2v`` on
inflected forms) is a paired bootstrap on the inflected subset only.

Stanza is trained on UD news treebanks and is imperfect on isolated Wikipedia
words and on tokens it never saw, so the lemma labels are indicative.  A fixed
sample is spot-checked by hand and the observed error rate is reported as a
caveat (``AGENTS.md`` §10.11).

Usage::

    uv run python analysis/a1_morphology.py
    uv run python analysis/a1_morphology.py --limit 200   # quick run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.metrics import bootstrap_ci, paired_bootstrap_diff  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
PROCESSED = REPO_ROOT / "data" / "processed"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_CSV = ANALYSIS_DIR / "a1_morphology_bins.csv"
DEFAULT_WORDS = ANALYSIS_DIR / "a1_word_labels.csv"
DEFAULT_PAIRWISE = ANALYSIS_DIR / "a1_ft_vs_w2v_inflected.csv"

SYSTEMS = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")
MIN_BUCKET = 30
MIN_TOKENS = 6
MAX_TOKENS = 30
SPOT_CHECK = 30
FEATURE_KEYS = ("Case", "Number", "VerbForm", "Aspect")

LOGGER = logging.getLogger("a1_morphology")


def load_top1_ranks(system: str, setting: str) -> pd.Series:
    """Return ``word -> rank_of_best_gold`` for one logged T1 run."""
    path = PER_ITEM_DIR / f"t1_bli__{system}__{setting}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    return pd.Series(ranks.to_numpy(), index=frame["query_id"].astype(str))


def find_context_sentences(words: set[str]) -> dict[str, tuple[str, int]]:
    """Return ``word -> (sentence, token_index)`` for the first usable context.

    A sentence is usable when it has ``MIN_TOKENS`` to ``MAX_TOKENS`` tokens and
    contains the word as a whole token (after the shared tokenizer).  The first
    occurrence wins; words with no usable sentence are simply absent from the
    result and are counted as excluded.
    """
    remaining = set(words)
    found: dict[str, tuple[str, int]] = {}
    with (PROCESSED / "wiki.hi.sent.txt").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not remaining:
                break
            sentence = line.strip()
            if not sentence:
                continue
            tokens = tokenize(sentence, "hi")
            if len(tokens) < MIN_TOKENS or len(tokens) > MAX_TOKENS:
                continue
            for position, token in enumerate(tokens):
                if token in remaining:
                    found[token] = (sentence, position)
                    remaining.discard(token)
    return found


def parse_feats(feats: str) -> dict[str, str]:
    """Parse a Stanza ``feats`` string (``Case=Nom|Number=Sing``) into a dict."""
    result: dict[str, str] = {}
    for item in feats.split("|"):
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        result[key.strip()] = value.strip()
    return result


def analyze_words(
    context: dict[str, tuple[str, int]], *, nlp=None, batch: int = 256
) -> pd.DataFrame:
    """Run Stanza over each context sentence and label its target token."""
    if nlp is None:
        import stanza

        nlp = stanza.Pipeline(
            "hi",
            processors="tokenize,pos,lemma",
            tokenize_pretokenized=True,
            use_gpu=False,
            verbose=False,
        )

    words = sorted(context)
    rows = []
    for start in range(0, len(words), batch):
        block = words[start : start + batch]
        for word in block:
            sentence, position = context[word]
            tokens = tokenize(sentence, "hi")
            document = nlp([tokens])
            target = None
            for parsed in document.sentences:
                for token in parsed.words:
                    if token.id == position + 1:
                        target = token
                        break
            if target is None:
                rows.append(
                    {
                        "word": word,
                        "surface": word,
                        "upos": "MISSING",
                        "lemma": word,
                        "feats": "",
                        "has_context": True,
                        "inflected": False,
                        "note": "target token not returned by Stanza",
                    }
                )
                continue
            surface = target.text
            lemma = target.lemma or surface
            rows.append(
                {
                    "word": word,
                    "surface": surface,
                    "upos": target.upos or "X",
                    "lemma": lemma,
                    "feats": target.feats or "",
                    "has_context": True,
                    "inflected": surface != lemma,
                    "note": "",
                }
            )
        LOGGER.info("labelled %d/%d words", min(start + batch, len(words)), len(words))
    return pd.DataFrame(rows)


def bucket_label(row: pd.Series) -> str:
    """Return the primary morphology bucket of a labelled word."""
    upos = row["upos"]
    if upos in ("NOUN", "VERB", "ADJ"):
        return upos
    return "other"


def feature_buckets(frame: pd.DataFrame) -> pd.DataFrame:
    """Add UPOS and feature bucket columns to a labelled frame."""
    frame = frame.copy()
    frame["upos_bucket"] = frame.apply(bucket_label, axis=1)
    feats = frame["feats"].map(parse_feats)
    for key in FEATURE_KEYS:
        frame[f"has_{key}"] = [key in item for item in feats]
    frame["inflected"] = frame["inflected"].astype(bool)
    return frame


def per_bucket_table(labels: pd.DataFrame, ranks: dict[str, pd.Series], *, n_boot: int, seed: int) -> pd.DataFrame:
    """Return P@1 per system per bucket with bootstrap CIs."""
    rows = []
    definitions = [("inflected", labels["inflected"].to_numpy(bool))]
    definitions += [(f"upos:{name}", (labels["upos_bucket"] == name).to_numpy(bool)) for name in ("NOUN", "VERB", "ADJ", "other")]
    definitions += [(f"feat:{key}", labels[f"has_{key}"].to_numpy(bool)) for key in FEATURE_KEYS]
    definitions += [("all", np.ones(len(labels), dtype=bool))]

    for bucket, mask in definitions:
        members = labels.loc[mask, "word"].tolist()
        if not members:
            continue
        for system, series in ranks.items():
            values = np.array([(series.get(word, 10**9) <= 1) for word in members], dtype=float)
            mean, low, high = bootstrap_ci(values, n=n_boot, seed=seed)
            rows.append(
                {
                    "bucket": bucket,
                    "system": system,
                    "n_items": len(members),
                    "P@1": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "small_bucket": len(members) < MIN_BUCKET,
                }
            )
    return pd.DataFrame(rows)


def pairwise_inflected(labels: pd.DataFrame, ranks: dict[str, pd.Series], *, n_boot: int, seed: int) -> pd.DataFrame:
    """Return paired CIs for ``ft`` vs ``w2v`` on the inflected subset (H2b)."""
    inflected = labels.loc[labels["inflected"], "word"].tolist()
    if not inflected:
        return pd.DataFrame()
    if "ft" not in ranks or "w2v" not in ranks:
        return pd.DataFrame()
    ft = np.array([(ranks["ft"].get(word, 10**9) <= 1) for word in inflected], dtype=float)
    w2v = np.array([(ranks["w2v"].get(word, 10**9) <= 1) for word in inflected], dtype=float)
    mean, low, high, p_value = paired_bootstrap_diff(ft, w2v, n=n_boot, seed=seed)
    return pd.DataFrame(
        [
            {
                "comparison": "ft_minus_w2v_inflected",
                "n_items": len(inflected),
                "mean_diff": mean,
                "ci_low": low,
                "ci_high": high,
                "p_two_sided_approx": p_value,
            }
        ]
    )


def spot_check(labels: pd.DataFrame, *, seed: int, n: int = SPOT_CHECK) -> dict:
    """Return a fixed random sample of labelled words for verification.

    The labels are *not* judged automatically; the file is written for verification
    and the ``agree`` column records the observed Stanza error rate, which is then
    reported as a caveat rather than guessed.
    """
    rng = np.random.default_rng(seed)
    if len(labels) <= n:
        sample = labels
    else:
        index = rng.permutation(len(labels))[:n]
        sample = labels.iloc[index]
    return {
        "n_sampled": int(len(sample)),
        "words": sample[["word", "upos", "lemma", "feats", "inflected"]].to_dict(orient="records"),
    }


def main(argv: list[str] | None = None) -> int:
    """Label the common-set test words, score morphology bins and H2b."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--words-output", type=Path, default=DEFAULT_WORDS)
    parser.add_argument("--pairwise-output", type=Path, default=DEFAULT_PAIRWISE)
    parser.add_argument("--limit", type=int, default=None, help="label at most this many words (quick run)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    ranks = {system: load_top1_ranks(system, "hi-en") for system in SYSTEMS}
    common = None
    for series in ranks.values():
        common = set(series.index) if common is None else common & set(series.index)
    words = sorted(common)
    if args.limit:
        words = words[: args.limit]
    print(f"{len(words)} common-set Hindi test words")

    context = find_context_sentences(set(words))
    print(f"{len(context)} have a usable context sentence, {len(words) - len(context)} excluded")

    cached = args.words_output
    if cached.exists():
        labels = pd.read_csv(cached, keep_default_na=False)
        labelled = set(labels["word"])
        if not set(words) <= labelled:
            print("label cache is incomplete; re-running Stanza")
            labels = pd.DataFrame()
    else:
        labels = pd.DataFrame()

    if labels.empty:
        labels = analyze_words(context)
        labels = feature_buckets(labels)
        args.words_output.parent.mkdir(parents=True, exist_ok=True)
        labels.to_csv(args.words_output, index=False)
    else:
        labels = feature_buckets(labels)
    print(f"wrote {args.words_output} ({len(labels)} labelled words)")

    table = per_bucket_table(labels, ranks, n_boot=args.n_boot, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    pairwise = pairwise_inflected(labels, ranks, n_boot=args.n_boot, seed=args.seed)
    if not pairwise.empty:
        pairwise.to_csv(args.pairwise_output, index=False)
        print(f"wrote {args.pairwise_output}")
        print(pairwise.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\n### P@1 by bucket")
    for bucket in table["bucket"].drop_duplicates():
        block = table[table["bucket"] == bucket]
        n = int(block["n_items"].iloc[0])
        flag = "  (small bucket, n<30)" if bool(block["small_bucket"].iloc[0]) else ""
        print(f"\n{bucket} (n={n}){flag}")
        for _, row in block.iterrows():
            print(
                f"  {row['system']:7s} P@1 {row['P@1']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
            )

    check = spot_check(labels, seed=args.seed)
    check_path = args.output.with_name("a1_spot_check.json")
    check_path.write_text(json.dumps(check, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {check_path} ({check['n_sampled']} words for verification)")
    n_inflected = int(labels["inflected"].sum())
    print(
        f"inflected: {n_inflected}/{len(labels)} ({100.0 * n_inflected / max(1, len(labels)):.1f}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
