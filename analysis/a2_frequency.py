"""A2 (S35): T1 accuracy by corpus-frequency bin and out-of-vocabulary rate.

H2's first clause is about *frequent* words, and T1's test split is drawn from
MUSE ranks 5,000 to 6,500, i.e. relatively rare words.  This analysis bins the
common-set T1 queries by their frequency in the Hindi Wikipedia training
corpus and recomputes P@1 per system per bin, so the word-level comparison is
read at the right frequency.

Two views are produced:

1. **Bins by Hindi corpus count.**  The common-set queries are split into
   terciles by count, and the S24 cross-validated band is added as a
   genuinely very-frequent reference bin.  P@1 and P@5 are reported per bin
   with percentile bootstrap CIs (queries are the resampling unit; words do not
   cluster, so a plain item bootstrap is correct here).
2. **Out-of-vocabulary rate per system on the full test dictionary.**  Word2Vec
   cannot embed an OOV word at all, whereas fastText (subwords) and the encoders
   can, and the shared-candidate restriction (D02) already excludes both sides'
   missing words.  OOV is therefore measured against each system's own
   vocabulary on the *unfiltered* MUSE test source words, so the cost of the
   common-set filter is visible rather than hidden.

No retrieval is re-run: every number comes from ``results/per_item/`` plus the
frequency table and each system's vocabulary.

Usage::

    uv run python analysis/a2_frequency.py
    uv run python analysis/a2_frequency.py --no-plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.embeddings import align, static  # noqa: E402
from src.metrics import bootstrap_ci  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
PROCESSED = REPO_ROOT / "data" / "processed"
MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
PLOT_DIR = REPO_ROOT / "results" / "plots"

DEFAULT_CSV = ANALYSIS_DIR / "a2_frequency_bins.csv"
DEFAULT_OOV = ANALYSIS_DIR / "a2_oov_rates.csv"
FASTTEXT_RAW = REPO_ROOT / "data" / "raw" / "fasttext"
PRETRAINED_FILES = {"hi": "wiki.hi.align.vec", "en": "wiki.en.align.vec"}

SYSTEMS = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")
TERCILES = ("low", "mid", "high")


def read_counts(lang: str) -> dict[str, int]:
    """Return ``word -> count`` from ``wordcounts_<lang>.tsv``."""
    counts: dict[str, int] = {}
    with (PROCESSED / f"wordcounts_{lang}.tsv").open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.rstrip("\n")
            if not stripped:
                continue
            word, count = stripped.split("\t")
            counts[word] = int(count)
    return counts


def load_top1(system: str, setting: str) -> pd.Series:
    """Return ``query_id -> (rank <= 1)`` for one logged T1 run."""
    path = PER_ITEM_DIR / f"t1_bli__{system}__{setting}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    return pd.Series(
        (ranks <= 1).to_numpy(dtype=float), index=frame["query_id"].astype(str), name=system
    )


def tercile_edges(counts: dict[str, int], words: list[str]) -> tuple[float, float]:
    """Return the 33rd and 67th percentile of the words' corpus counts."""
    values = np.array([counts.get(word, 0) for word in words], dtype=float)
    low, high = np.percentile(values, [100.0 / 3.0, 200.0 / 3.0])
    return float(low), float(high)


def assign_tercile(count: int, low: float, high: float) -> str:
    """Return the tercile label of a count (half-open intervals)."""
    if count < low:
        return "low"
    if count < high:
        return "mid"
    return "high"


def bin_table(counts: dict[str, int], *, n_boot: int, seed: int) -> pd.DataFrame:
    """Return P@1/P@5 per system per frequency bin, over the common query set."""
    common = None
    series = {}
    for system in SYSTEMS:
        values = load_top1(system, "hi-en")
        series[system] = values
        common = values.index if common is None else common.intersection(values.index)
    assert common is not None
    words = sorted(common)
    low_edge, high_edge = tercile_edges(counts, words)
    bin_of = {word: assign_tercile(counts.get(word, 0), low_edge, high_edge) for word in words}

    rows = []
    for system in SYSTEMS:
        values = series[system]
        ranks = pd.read_csv(
            PER_ITEM_DIR / f"t1_bli__{system}__hi-en.csv", keep_default_na=False
        )
        ranks["query_id"] = ranks["query_id"].astype(str)
        rank_by_word = dict(zip(ranks["query_id"], pd.to_numeric(ranks["rank_of_best_gold"], errors="raise").astype(int)))
        for label in TERCILES:
            members = [word for word in words if bin_of[word] == label]
            if not members:
                continue
            rank_values = np.array([rank_by_word[word] for word in members], dtype=int)
            p1, p1_low, p1_high = bootstrap_ci((rank_values <= 1).astype(float), n=n_boot, seed=seed)
            p5, p5_low, p5_high = bootstrap_ci((rank_values <= 5).astype(float), n=n_boot, seed=seed)
            rows.append(
                {
                    "system": system,
                    "bin": label,
                    "count_min": int(min(counts.get(w, 0) for w in members)),
                    "count_max": int(max(counts.get(w, 0) for w in members)),
                    "n_items": len(members),
                    "P@1": p1,
                    "P@1_ci_low": p1_low,
                    "P@1_ci_high": p1_high,
                    "P@5": p5,
                    "P@5_ci_low": p5_low,
                    "P@5_ci_high": p5_high,
                }
            )

    # The S24 very-frequent band, on its own per-item file.
    for system in SYSTEMS:
        path = PER_ITEM_DIR / f"t1_bli__{system}__hi-en_cvfreq.csv"
        if not path.exists():
            continue
        ranks = pd.read_csv(path, keep_default_na=False)
        values = pd.to_numeric(ranks["rank_of_best_gold"], errors="raise").astype(int).to_numpy()
        p1, p1_low, p1_high = bootstrap_ci((values <= 1).astype(float), n=n_boot, seed=seed)
        p5, p5_low, p5_high = bootstrap_ci((values <= 5).astype(float), n=n_boot, seed=seed)
        rows.append(
            {
                "system": system,
                "bin": "cvfreq_band",
                "count_min": np.nan,
                "count_max": np.nan,
                "n_items": len(values),
                "P@1": p1,
                "P@1_ci_low": p1_low,
                "P@1_ci_high": p1_high,
                "P@5": p5,
                "P@5_ci_low": p5_low,
                "P@5_ci_high": p5_high,
            }
        )
    return pd.DataFrame(rows)


def punctuation_bearing(word: str) -> bool:
    """Return whether ``word`` contains a non-letter character (drops such words)."""
    return not all(char.isalpha() for char in word)


def vocabulary(system: str, lang: str) -> set[str]:
    """Return the vocabulary of a static or encoder system for ``lang``."""
    if system == "ft_ref":
        limit = int(static.load_models_config()["static"]["vocab_cap"])
        vectors = static.load_pretrained(FASTTEXT_RAW / PRETRAINED_FILES[lang], limit=limit)
        return static.vocabulary(vectors)
    if system in ("w2v", "ft"):
        return static.vocabulary(static.load(system, lang))
    # Encoders share the same candidate pool they were encoded over.
    if system in ("labse", "me5", "muril"):
        return set(load_candidates(lang))
    raise ValueError(f"unknown system {system!r}")


def load_candidates(lang: str) -> list[str]:
    """Return the shared candidate vocabulary for ``lang``."""
    return [
        line.rstrip("\n")
        for line in (PROCESSED / f"candidates_{lang}.txt").open("r", encoding="utf-8")
        if line.strip()
    ]


def read_test_dictionary(path: Path) -> dict[str, set[str]]:
    """Return ``source -> {gold target words}`` from one MUSE test file."""
    entries: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.rstrip("\n")
            if not stripped:
                continue
            source, target = stripped.split("\t")
            entries.setdefault(source.strip(), set()).add(target.strip())
    return entries


def oov_table() -> pd.DataFrame:
    """Return source- and target-side vocabulary coverage per system.

    D02/D23 intersect the shared candidate pool with every static vocabulary, so
    a **source** word that any static system cannot embed was already excluded
    before evaluation: source-side OOV is zero by construction for the systems
    that share that pool, which is reported here rather than implied.  The real
    cost of the restriction is on the **target** side, where a system may lack a
    gold translation.  Columns:

    * ``src_native_rate`` — fraction of the full test source words in the
      system's own vocabulary (the pool is not applied);
    * ``src_shared_rate`` — fraction in the shared pool the common set uses;
    * ``gold_native_rate`` — fraction of all gold target words in the system's
      own target vocabulary;
    * ``gold_shared_rate`` — fraction in the shared target pool.

    Word2Vec has no OOV mechanism, so its native rates are the true coverage;
    fastText and the encoders can technically embed any string, but D02 keeps
    them on the shared pool, so their effective rate is the shared one.
    """
    entries = read_test_dictionary(MUSE_DIR / "hi-en.5000-6500.txt")
    source_words = list(entries)
    gold_words = sorted({word for gold in entries.values() for word in gold})
    n_source = len(source_words)
    n_gold = len(gold_words)

    shared_src = set(load_candidates("hi"))
    shared_tgt = set(load_candidates("en"))

    rows = []
    for system in SYSTEMS:
        src_vocab = vocabulary(system, "hi")
        tgt_vocab = vocabulary(system, "en")
        rows.append(
            {
                "system": system,
                "n_test_source_words": n_source,
                "n_gold_words": n_gold,
                "src_native_rate": len([w for w in source_words if w in src_vocab]) / n_source,
                "src_shared_rate": len([w for w in source_words if w in shared_src]) / n_source,
                "gold_native_rate": len([w for w in gold_words if w in tgt_vocab]) / n_gold,
                "gold_shared_rate": len([w for w in gold_words if w in shared_tgt]) / n_gold,
            }
        )
    return pd.DataFrame(rows)


def make_plot(table: pd.DataFrame, path: Path) -> None:
    """Write the per-bin P@1 figure (PDF and PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["low", "mid", "high", "cvfreq_band"]
    systems = [system for system in SYSTEMS if system in set(table["system"])]
    width = 0.8 / max(1, len(systems))
    positions = np.arange(len(order))

    figure, axis = plt.subplots(figsize=(8.0, 4.0))
    for offset, system in enumerate(systems):
        block = table[table["system"] == system].set_index("bin").reindex(order)
        values = block["P@1"].to_numpy(dtype=float)
        low = values - block["P@1_ci_low"].to_numpy(dtype=float)
        high = block["P@1_ci_high"].to_numpy(dtype=float) - values
        axis.bar(
            positions + offset * width - 0.4 + width / 2,
            values,
            width=width,
            yerr=[low, high],
            capsize=2,
            label=system,
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(["low", "mid", "high", "cvfreq band"])
    axis.set_ylabel("P@1 (T1 hi-en)")
    axis.set_title("Word-level induction by Hindi-corpus frequency bin")
    axis.legend(fontsize=7, frameon=False, ncol=2)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Compute the frequency-bin table, the OOV table and the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--oov-output", type=Path, default=DEFAULT_OOV)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    counts = read_counts("hi")
    table = bin_table(counts, n_boot=args.n_boot, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    counts_frame = pd.DataFrame({"word": list(counts), "count": list(counts.values())})
    print(f"Hindi corpus: {len(counts)} types, {int(counts_frame['count'].sum())} tokens")

    for label in ("low", "mid", "high", "cvfreq_band"):
        block = table[table["bin"] == label]
        if block.empty:
            continue
        n = int(block["n_items"].iloc[0])
        print(f"\n### bin {label} (n={n})")
        for _, row in block.iterrows():
            print(
                f"  {row['system']:7s} P@1 {row['P@1']:.3f} [{row['P@1_ci_low']:.3f}, {row['P@1_ci_high']:.3f}]"
                f"  P@5 {row['P@5']:.3f}"
            )

    oov = oov_table()
    oov.to_csv(args.oov_output, index=False)
    print(f"\nwrote {args.oov_output}")
    print(oov.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    if not args.no_plot:
        plot_path = PLOT_DIR / "a2_frequency_bins"
        make_plot(table, plot_path)
        print(f"\nwrote {plot_path}.pdf and {plot_path}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
