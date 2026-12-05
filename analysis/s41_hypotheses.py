"""S41: the hypothesis table (H1, H2a, H2b, H3) with verdicts and numbers.

This collects the already-computed analyses and applies the pre-registered
decision rules from ``AGENTS.md`` §9.5.  It performs no scoring of its own beyond
the paired bootstrap that a rule needs; every input is a file an earlier
analysis wrote, so the table is a summary, not a new experiment.  The verdict
strings are **drafts**; a human approves the final wording (``AGENTS.md`` §3).

Inputs
------
* H1 — ``results/analysis/gaps.csv`` and ``gaps_grid.csv`` (S34).
* H2a — the very-frequent band (``hi-en_cvfreq``) and the top frequency tercile,
  from ``results/analysis/a2_frequency_bins.csv`` (S35).  H2a is "static matches
  or beats the pretrained system on frequent words": matched when the best
  static P@1 is within the paired CI of zero of the best pretrained P@1.
* H2b — ``ft`` vs ``w2v`` on the inflected subset, from
  ``results/analysis/a1_ft_vs_w2v_inflected.csv`` (S36): supported when the
  paired difference favours ``ft`` with a CI excluding 0.
* H3 — ``results/analysis/shuffle.csv`` (S39): supported when the pretrained
  encoders drop and the bag-of-words systems do not (their drop is asserted 0).

Output: ``results/analysis/hypotheses.csv`` (one row per clause).

Usage::

    uv run python analysis/s41_hypotheses.py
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

from src.metrics import paired_bootstrap_diff  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_OUTPUT = ANALYSIS_DIR / "hypotheses.csv"

STATIC_FAMILY = ("w2v", "ft")
PRETRAINED_FAMILY = ("labse", "me5")


def _best_by_t2(system_family: tuple[str, ...]) -> str:
    """Return the family member with the highest T2 hi-en MRR (D07)."""
    scores = {}
    for system in system_family:
        frame = pd.read_csv(PER_ITEM_DIR / f"t2_flores__{system}__hi-en.csv", keep_default_na=False)
        ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").to_numpy(dtype=float)
        scores[system] = float(np.mean(1.0 / ranks))
    return max(system_family, key=lambda name: scores[name])


def _top1(system: str, task: str, setting: str) -> pd.Series:
    """Return ``query_id -> (rank <= 1)`` for one run."""
    frame = pd.read_csv(PER_ITEM_DIR / f"{task}__{system}__{setting}.csv", keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    return pd.Series((ranks <= 1).to_numpy(dtype=float), index=frame["query_id"].astype(str))


def h1_row(*, n_boot: int, seed: int) -> dict:
    """Return the H1 verdict, read from S34's persisted decision if present."""
    verdict_path = ANALYSIS_DIR / "gaps_verdict.json"
    gaps_path = ANALYSIS_DIR / "gaps.csv"
    if not gaps_path.exists():
        raise SystemExit(f"{gaps_path} missing; run analysis/s34_gaps.py first")
    gaps = pd.read_csv(gaps_path).set_index("task")
    g1, g2, g3 = (float(gaps.loc[key, "gap"]) for key in ("T1", "T2", "T3"))
    ordered = g1 < g2 < g3
    if verdict_path.exists():
        payload = json.loads(verdict_path.read_text(encoding="utf-8"))
        decision = payload["verdict"]
        adjacent = payload.get("adjacent", [])
    else:
        decision = "see gaps.csv (S34)"
        adjacent = []
    return {
        "hypothesis": "H1",
        "claim": "gap between best pretrained and best static widens with granularity",
        "verdict": decision,
        "detail": {
            "gap_T1": round(g1, 4),
            "gap_T2": round(g2, 4),
            "gap_T3": round(g3, 4),
            "ordered": bool(ordered),
            "adjacent": adjacent,
        },
    }


def h2a_row(*, n_boot: int, seed: int) -> dict:
    """Return the H2a verdict: static matches/beats pretrained on frequent words.

    ``top_tercile`` is restricted to the **high** frequency bin (the top tercile of
    the common-set queries by Hindi corpus count), which is the same 490-word set
    the bin analysis and the report use, not the full common set.  ``very_frequent``
    is the S24 cross-validated band.  Both bands use A2's own bin assignment so the
    two analyses cannot drift apart.
    """
    path = ANALYSIS_DIR / "a2_frequency_bins.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing; run analysis/a2_frequency.py first")
    from analysis.a2_frequency import assign_tercile, read_counts, tercile_edges

    best_static = _best_by_t2(STATIC_FAMILY)
    best_pretrained = _best_by_t2(PRETRAINED_FAMILY)

    # The high frequency bin: recompute A2's tercile edges over the common query set
    # and keep only the words in the top tercile.
    static_full = _top1(best_static, "t1_bli", "hi-en")
    pretrained_full = _top1(best_pretrained, "t1_bli", "hi-en")
    common = static_full.index.intersection(pretrained_full.index)
    counts = read_counts("hi")
    low_edge, high_edge = tercile_edges(counts, list(common))
    high_words = [word for word in common if assign_tercile(counts.get(word, 0), low_edge, high_edge) == "high"]

    details = {}
    supported_bands = []
    bands = (
        ("top_tercile", static_full.loc[high_words], pretrained_full.loc[high_words]),
        ("very_frequent", _top1(best_static, "t1_bli", "hi-en_cvfreq"), _top1(best_pretrained, "t1_bli", "hi-en_cvfreq")),
    )
    for band, static, pretrained in bands:
        joined = pd.concat([static.rename("s"), pretrained.rename("p")], axis=1, join="inner")
        mean, low, high, _ = paired_bootstrap_diff(
            joined["p"].to_numpy(), joined["s"].to_numpy(), n=n_boot, seed=seed
        )
        details[band] = {
            "best_static": best_static,
            "best_pretrained": best_pretrained,
            "n_items": int(len(joined)),
            "pretrained_minus_static": round(float(mean), 4),
            "ci_low": round(float(low), 4),
            "ci_high": round(float(high), 4),
            "static_matches": bool(low <= 0.0),
        }
        supported_bands.append(bool(low <= 0.0))

    verdict = "supported" if all(supported_bands) else "not supported"
    if any(supported_bands) and not all(supported_bands):
        verdict = "partially supported"
    return {
        "hypothesis": "H2a",
        "claim": "static matches or beats pretrained on frequent-word lexicon induction",
        "verdict": verdict,
        "detail": details,
    }


def h2b_row() -> dict:
    """Return the H2b verdict: fastText beats Word2Vec on inflected forms."""
    path = ANALYSIS_DIR / "a1_ft_vs_w2v_inflected.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing; run analysis/a1_morphology.py first")
    table = pd.read_csv(path).iloc[0]
    supported = float(table["mean_diff"]) > 0 and float(table["ci_low"]) > 0
    return {
        "hypothesis": "H2b",
        "claim": "fastText beats Word2Vec on inflected forms",
        "verdict": "supported" if supported else "not supported",
        "detail": {
            "n_items": int(table["n_items"]),
            "ft_minus_w2v": round(float(table["mean_diff"]), 4),
            "ci_low": round(float(table["ci_low"]), 4),
            "ci_high": round(float(table["ci_high"]), 4),
        },
    }


def h3_row(*, n_boot: int, seed: int) -> dict:
    """Return the H3 verdict: shuffling hurts only the pretrained models."""
    path = ANALYSIS_DIR / "shuffle.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing; run analysis/a6_shuffling.py first")
    table = pd.read_csv(path)
    # H3 is about the direct systems; MT-based rows (bm25_mt) are excluded because
    # they translate the shuffled query (checklist X5.3).
    direct = table[~table.get("mt_dependent", False).astype(bool)] if "mt_dependent" in table else table
    bag = direct[direct["bag_of_words"].astype(bool)]
    pretrained = direct[~direct["bag_of_words"].astype(bool)]
    bag_zero = bool((bag["shuffle_effect"].abs() < 1e-9).all()) if not bag.empty else True
    pretrained_drop = {
        row["system"]: {
            "effect": round(float(row["shuffle_effect"]), 4),
            "ci_low": round(float(row["shuffle_ci_low"]), 4),
            "ci_high": round(float(row["shuffle_ci_high"]), 4),
        }
        for _, row in pretrained.iterrows()
    }
    pretrained_hurt = bool(
        ((pretrained["shuffle_effect"] < 0) & (pretrained["shuffle_ci_high"] < 0)).any()
    )
    # The claim is "hurts only the pretrained models": bag-of-words zero and at
    # least one pretrained system significantly hurt.
    if bag_zero and pretrained_hurt:
        verdict = "supported"
    elif bag_zero and not pretrained_hurt:
        verdict = "not supported"
    else:
        verdict = "not supported (bag-of-words drop non-zero)"
    mt_drop = None
    if "mt_dependent" in table:
        mt = table[table["mt_dependent"].astype(bool)]
        if not mt.empty:
            mt_drop = {
                row["system"]: round(float(row["shuffle_effect"]), 4) for _, row in mt.iterrows()
            }
    return {
        "hypothesis": "H3",
        "claim": "word shuffling hurts only the pretrained models",
        "verdict": verdict,
        "detail": {
            "bag_of_words_zero": bag_zero,
            "pretrained_drops": pretrained_drop,
            "mt_dependent_drops_reported_separately": mt_drop,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Assemble the hypothesis table from the S34-S39 outputs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rows = [
        h1_row(n_boot=args.n_boot, seed=args.seed),
        h2a_row(n_boot=args.n_boot, seed=args.seed),
        h2b_row(),
        h3_row(n_boot=args.n_boot, seed=args.seed),
    ]
    table = pd.DataFrame(rows)
    table["status"] = "draft; human wording required (AGENTS.md §3, §9.5)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(table)} rows)")

    for _, row in table.iterrows():
        print(f"\n{row['hypothesis']}: {row['verdict']}")
        print(f"  claim: {row['claim']}")
        print(f"  detail: {row['detail']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
