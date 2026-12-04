"""A4 (S37): T1 accuracy by Hindi vocabulary layer.

Hindi vocabulary mixes several historical strata, and a static model trained on
a 37M-token Wikipedia sample may handle them unequally: a Sanskritic word can
share a transparent stem with its relatives, while a Perso-Arabic or English
loan may be orthographically isolated from its translations.  This analysis
labels every Hindi T1 common-set query by its etymological layer and reports
P@1 per layer per system.

The label comes from the Kaikki Hindi Wiktionary extract (one JSON object per
line).  For a query word the script collects every entry whose ``word`` equals
it (a word can have several parts of speech) and classifies by rules over the
``etymology_text`` and category names, in this priority order:

* **Perso-Arabic** — the etymology mentions Persian or Arabic;
* **English** — mentions English (or is tagged as an English borrowing);
* **Sanskritic** — mentions Sanskrit (tatsama/tadbhava), before Prakrit, so a
  Sanskrit-derived word through Prakrit is still labelled Sanskritic;
* **other loan** — mentions Portuguese, Turkish, Dutch, French, etc.;
* **unknown** — no etymological signal, or the word is absent from the extract.

The exact rules, with the keyword lists, are written to
``docs/vocab_layer_rules.md`` so the classification is reproducible and its
coverage is honest.  Many words will be ``unknown``; they are reported, never
guessed (PLAN S37).  A fixed random sample of 30 labelled words is written for a
human to check.

No retrieval is re-run: P@1 comes from the logged per-item files.

Usage::

    uv run python analysis/a4_vocab_layers.py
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

from src.metrics import bootstrap_ci  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DOCS = REPO_ROOT / "docs"
KAIKKI = REPO_ROOT / "data" / "raw" / "kaikki" / "kaikki.org-dictionary-Hindi.jsonl"

DEFAULT_CSV = ANALYSIS_DIR / "a4_vocab_layers.csv"
DEFAULT_ASSIGN = ANALYSIS_DIR / "a4_word_layers.csv"
DEFAULT_RULES = DOCS / "vocab_layer_rules.md"

SYSTEMS = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")
LAYERS = ("Sanskritic", "Perso-Arabic", "English", "other loan", "unknown")
MIN_BUCKET = 30
SPOT_CHECK = 30

# Priority-ordered keyword rules.  A layer is chosen by the first matching rule,
# so Sanskrit is checked after Perso-Arabic and English: a word borrowed through
# Persian that ultimately derives from Arabic is Perso-Arabic in Hindi, and a
# Sanskritic word that went through Prakrit is still Sanskritic, not "other".
RULES = (
    ("Perso-Arabic", ("Persian", "Arabic")),
    ("English", ("English",)),
    ("Sanskritic", ("Sanskrit",)),
    ("other loan", ("Portuguese", "Turkish", "Dutch", "French", "Greek", "Chinese", "Japanese")),
)

CATEGORY_RULES = (
    ("Perso-Arabic", ("from Persian", "from Arabic")),
    ("English", ("from English", "English borrowings", "English derivations")),
    ("Sanskritic", ("from Sanskrit", "Sanskrit borrowings", "Sanskrit derivations")),
)


def classify(etymology_text: str, category_names: list[str]) -> str:
    """Return the vocabulary layer of one entry by the priority rules."""
    text = etymology_text or ""
    for layer, keywords in RULES:
        if any(keyword in text for keyword in keywords):
            return layer
    joined = " | ".join(category_names)
    for layer, keywords in CATEGORY_RULES:
        if any(keyword in joined for keyword in keywords):
            return layer
    return "unknown"


def category_names(entry: dict) -> list[str]:
    """Return every category name attached to the entry's senses and top level."""
    names: list[str] = []
    for category in entry.get("categories", []):
        if isinstance(category, dict) and category.get("name"):
            names.append(str(category["name"]))
    for sense in entry.get("senses", []):
        for category in sense.get("categories", []) if isinstance(sense, dict) else []:
            if isinstance(category, dict) and category.get("name"):
                names.append(str(category["name"]))
    return names


def load_layers(words: set[str], path: Path = KAIKKI) -> dict[str, dict]:
    """Return ``word -> {layer, n_entries, etymology}`` for the requested words.

    A word with several entries takes the layer of its first non-``unknown``
    entry; if all are ``unknown`` the word stays ``unknown``.  Words absent from
    the extract do not appear in the result and are counted as unlabelled.
    """
    found: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            word = entry.get("word")
            if word not in words:
                continue
            layer = classify(entry.get("etymology_text", ""), category_names(entry))
            record = found.setdefault(
                word, {"layer": "unknown", "n_entries": 0, "etymology": ""}
            )
            record["n_entries"] += 1
            if layer != "unknown" and record["layer"] == "unknown":
                record["layer"] = layer
                record["etymology"] = (entry.get("etymology_text") or "")[:200]
    return found


def load_ranks(system: str, setting: str) -> pd.Series:
    """Return ``word -> rank_of_best_gold`` for one logged T1 run."""
    path = PER_ITEM_DIR / f"t1_bli__{system}__{setting}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    return pd.Series(ranks.to_numpy(), index=frame["query_id"].astype(str))


def layer_table(labelled: pd.DataFrame, ranks: dict[str, pd.Series], *, n_boot: int, seed: int) -> pd.DataFrame:
    """Return P@1 per layer per system with bootstrap CIs."""
    rows = []
    for layer in LAYERS:
        members = labelled.loc[labelled["layer"] == layer, "word"].tolist()
        if not members:
            continue
        for system, series in ranks.items():
            values = np.array([(series.get(word, 10**9) <= 1) for word in members], dtype=float)
            mean, low, high = bootstrap_ci(values, n=n_boot, seed=seed)
            rows.append(
                {
                    "layer": layer,
                    "system": system,
                    "n_items": len(members),
                    "P@1": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "small_bucket": len(members) < MIN_BUCKET,
                }
            )
    return pd.DataFrame(rows)


def write_rules(path: Path, coverage: dict[str, int], n_total: int) -> None:
    """Write ``docs/vocab_layer_rules.md`` describing the exact rules and coverage."""
    lines = [
        "# Vocabulary-layer rules (A4, S37)",
        "",
        "Generated by `analysis/a4_vocab_layers.py`. Labels for the Hindi T1",
        "common-set queries, from the Kaikki Hindi Wiktionary extract",
        "(`data/raw/kaikki/kaikki.org-dictionary-Hindi.jsonl`).",
        "",
        "## Rule order",
        "",
        "A word takes the **first** matching layer below, checked over the",
        "`etymology_text` of all its entries, then over category names:",
        "",
    ]
    for index, (layer, keywords) in enumerate(RULES, start=1):
        lines.append(f"{index}. **{layer}** — etymology mentions any of: {', '.join(keywords)}")
    lines.append(f"{len(RULES) + 1}. **unknown** — no keyword matched, or the word is absent")
    lines += [
        "",
        "Category-name fallback (only when the etymology text gives no signal):",
        "",
    ]
    for layer, keywords in CATEGORY_RULES:
        lines.append(f"- **{layer}** — a category name contains any of: {', '.join(keywords)}")
    lines += [
        "",
        "Priority rationale: a Hindi word borrowed through Persian that ultimately",
        "derives from Arabic is Perso-Arabic in Hindi; a word inherited from",
        "Sanskrit through Prakrit is still Sanskritic rather than 'other'.",
        "",
        "## Coverage on the T1 common set",
        "",
        f"Total labelled query words: **{n_total}**.",
        "",
        "| layer | words | share |",
        "|---|---:|---:|",
    ]
    for layer in LAYERS:
        count = coverage.get(layer, 0)
        lines.append(f"| {layer} | {count} | {100.0 * count / max(1, n_total):.1f}% |")
    lines += [
        "",
        "Words absent from the extract are counted as `unknown`; they are reported,",
        "never guessed. Many Hindi Wikipedia words are not in a Wiktionary sample of",
        "this size, so a large `unknown` class is expected and is stated as a",
        "limitation, not hidden.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Label the common-set words, score per-layer P@1 and write the rules doc."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--assign-output", type=Path, default=DEFAULT_ASSIGN)
    parser.add_argument("--rules-output", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    ranks = {system: load_ranks(system, "hi-en") for system in SYSTEMS}
    common = None
    for series in ranks.values():
        common = set(series.index) if common is None else common & set(series.index)
    words = set(common)
    print(f"{len(words)} common-set Hindi query words")

    found = load_layers(words)
    missing = sorted(words - set(found))
    records = []
    for word in sorted(words):
        record = found.get(word, {"layer": "unknown", "n_entries": 0, "etymology": ""})
        records.append(
            {
                "word": word,
                "layer": record["layer"],
                "n_entries": record["n_entries"],
                "in_kaikki": word in found,
                "etymology": record["etymology"],
            }
        )
    labelled = pd.DataFrame(records)
    args.assign_output.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(args.assign_output, index=False)
    print(f"wrote {args.assign_output}")

    coverage = labelled["layer"].value_counts().to_dict()
    print(f"absent from Kaikki: {len(missing)}")
    print("layer coverage:", coverage)

    table = layer_table(labelled, ranks, n_boot=args.n_boot, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    write_rules(args.rules_output, coverage, len(words))
    print(f"wrote {args.rules_output}")

    print("\n### P@1 by vocabulary layer")
    for layer in LAYERS:
        block = table[table["layer"] == layer]
        if block.empty:
            continue
        n = int(block["n_items"].iloc[0])
        flag = "  (small, n<30)" if bool(block["small_bucket"].iloc[0]) else ""
        print(f"\n{layer} (n={n}){flag}")
        for _, row in block.iterrows():
            print(f"  {row['system']:7s} P@1 {row['P@1']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]")

    rng = np.random.default_rng(args.seed)
    sample = labelled.iloc[rng.permutation(len(labelled))[:SPOT_CHECK]] if len(labelled) > SPOT_CHECK else labelled
    check_path = args.output.with_name("a4_spot_check.csv")
    sample[["word", "layer", "n_entries", "etymology"]].to_csv(check_path, index=False)
    print(f"\nwrote {check_path} ({len(sample)} words for a human to verify)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
