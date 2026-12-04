"""A5 (S38): T2 accuracy by named-entity density in the sentence.

Named entities are a known weak point for subword and cross-lingual embeddings:
a transliterated Hindi proper noun and its English form share little surface
material and may sit far apart in the shared space.  If T2 errors cluster in
entity-dense sentences, that is direct evidence for the entity category of the
failure taxonomy.

Entities are tagged on the **English** side of each FLORES sentence with Stanza
NER (the Hindi side is a translation of the same content, so entity density
transfers).  Density is ``entity tokens / total tokens`` and is binned as
``0``, ``(0, 0.1]``, ``(0.1, 0.25]`` and ``above 0.25``; bins with fewer than 30
sentences are merged into their neighbour.  Acc@1 and MRR of T2 ``hi-en`` are
reported per bin per system with bootstrap CIs.

A Hindi NER model is not available in this checkout; that is noted as future
work only, not attempted.

No retrieval is re-run: the density depends only on the FLORES text, and the
metric comes from the logged per-item files.

Usage::

    uv run python analysis/a5_entity_density.py
    uv run python analysis/a5_entity_density.py --limit 200    # quick run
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

from src.metrics import bootstrap_ci  # noqa: E402
from src.tasks import parallel  # noqa: E402
from src.textproc import tokenize  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
FLORES_DIR = REPO_ROOT / "data" / "raw" / "flores"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_CSV = ANALYSIS_DIR / "a5_entity_density.csv"
DEFAULT_DENSITY = ANALYSIS_DIR / "a5_sentence_density.csv"

SYSTEMS = ("w2v", "ft", "ft_ref", "labse", "me5", "muril")
SETTING = "hi-en"
MIN_BIN = 30

LOGGER = logging.getLogger("a5_entity_density")


def density_bin(density: float) -> str:
    """Return the density bucket label for a value in ``[0, 1]``."""
    if density <= 0.0:
        return "0"
    if density <= 0.10:
        return "(0,0.1]"
    if density <= 0.25:
        return "(0.1,0.25]"
    return "(0.25,1]"


def entity_density(text: str, nlp) -> tuple[float, int, int]:
    """Return ``(density, entity_tokens, total_tokens)`` for one sentence."""
    document = nlp(text)
    total = len(tokenize(text, "en"))
    entity_tokens = 0
    for entity in document.ents:
        entity_tokens += len(tokenize(entity.text, "en"))
    density = entity_tokens / total if total else 0.0
    return density, entity_tokens, total


def measure_densities(pairs, nlp, *, cache: Path) -> pd.DataFrame:
    """Return ``pair_id -> density`` for the English side of every FLORES pair."""
    if cache.exists():
        frame = pd.read_csv(cache, keep_default_na=False)
        if len(frame) == len(pairs):
            print(f"reusing {cache} ({len(frame)} sentences)")
            return frame
        print(f"{cache} is stale ({len(frame)} vs {len(pairs)}); recomputing")

    rows = []
    for index, pair in enumerate(pairs):
        density, entity_tokens, total = entity_density(pair.en, nlp)
        rows.append(
            {
                "pair_id": pair.pair_id,
                "density": density,
                "entity_tokens": entity_tokens,
                "total_tokens": total,
                "bucket": density_bin(density),
            }
        )
        if (index + 1) % 250 == 0:
            LOGGER.info("tagged %d/%d sentences", index + 1, len(pairs))
    frame = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cache, index=False)
    return frame


def load_metrics(system: str) -> pd.DataFrame:
    """Return ``pair_id -> {top1, rr}`` for one logged T2 run."""
    path = PER_ITEM_DIR / f"t2_flores__{system}__{SETTING}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    frame["query_id"] = frame["query_id"].astype(str)
    frame["top1"] = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int).le(1).astype(float)
    frame["rr"] = pd.to_numeric(frame["rr"], errors="raise").astype(float)
    return frame[["query_id", "top1", "rr"]]


def merge_bins(density: pd.DataFrame) -> pd.DataFrame:
    """Merge bins with fewer than ``MIN_BIN`` sentences into their neighbour.

    Small bins are merged upward (``0`` into ``(0,0.1]`` first), and the result
    records the original and merged counts so the merge is visible, never silent.
    """
    order = ["0", "(0,0.1]", "(0.1,0.25]", "(0.25,1]"]
    counts = density["bucket"].value_counts().to_dict()
    mapping = {label: label for label in order}
    for label in order[:-1]:
        if counts.get(label, 0) < MIN_BIN and counts.get(label, 0) > 0:
            # Fold a small bin into the next non-empty bin.
            for target in order[order.index(label) + 1 :]:
                if counts.get(target, 0) > 0:
                    mapping[label] = target
                    break
    density = density.copy()
    density["bucket_merged"] = density["bucket"].map(mapping)
    return density


def bin_table(density: pd.DataFrame, metrics: dict[str, pd.DataFrame], *, n_boot: int, seed: int) -> pd.DataFrame:
    """Return Acc@1 and MRR per system per density bin with bootstrap CIs."""
    merged = merge_bins(density)
    rows = []
    for bucket in merged["bucket_merged"].drop_duplicates():
        members = set(merged.loc[merged["bucket_merged"] == bucket, "pair_id"])
        if not members:
            continue
        for system, frame in metrics.items():
            block = frame[frame["query_id"].isin(members)]
            if block.empty:
                continue
            acc, acc_low, acc_high = bootstrap_ci(block["top1"].to_numpy(), n=n_boot, seed=seed)
            mrr, mrr_low, mrr_high = bootstrap_ci(block["rr"].to_numpy(), n=n_boot, seed=seed)
            rows.append(
                {
                    "bucket": bucket,
                    "system": system,
                    "n_items": len(block),
                    "Acc@1": acc,
                    "Acc1_ci_low": acc_low,
                    "Acc1_ci_high": acc_high,
                    "MRR": mrr,
                    "MRR_ci_low": mrr_low,
                    "MRR_ci_high": mrr_high,
                    "small_bucket": len(block) < MIN_BIN,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Measure entity densities, score per-bin metrics and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--density-output", type=Path, default=DEFAULT_DENSITY)
    parser.add_argument("--limit", type=int, default=None, help="tag at most this many sentences (quick run)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pairs = parallel.load_flores_pairs(FLORES_DIR, splits=("dev", "devtest"))
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"{len(pairs)} FLORES pairs")

    import stanza

    nlp = stanza.Pipeline("en", processors="tokenize,ner", use_gpu=False, verbose=False)
    density = measure_densities(pairs, nlp, cache=args.density_output)
    print(f"wrote {args.density_output}")

    metrics = {system: load_metrics(system) for system in SYSTEMS}
    table = bin_table(density, metrics, n_boot=args.n_boot, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    distribution = density["bucket"].value_counts().sort_index()
    print("\n### Entity-density distribution (before merging)")
    print(distribution.to_string())
    summary = {
        "n_sentences": int(len(density)),
        "mean_density": float(density["density"].mean()),
        "share_entity_free": float((density["density"] == 0).mean()),
        "bin_counts": {str(key): int(value) for key, value in distribution.items()},
    }
    summary_path = args.output.with_name("a5_entity_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary_path}")

    print("\n### T2 hi-en Acc@1 by entity density")
    for bucket in table["bucket"].drop_duplicates():
        block = table[table["bucket"] == bucket]
        n = int(block["n_items"].iloc[0])
        flag = "  (small, n<30)" if bool(block["small_bucket"].iloc[0]) else ""
        print(f"\n{bucket} (n={n}){flag}")
        for _, row in block.iterrows():
            print(
                f"  {row['system']:7s} Acc@1 {row['Acc@1']:.3f} [{row['Acc1_ci_low']:.3f}, {row['Acc1_ci_high']:.3f}]"
                f"  MRR {row['MRR']:.3f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
