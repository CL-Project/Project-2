"""S34: the H1 granularity gap analysis.

H1 (``AGENTS.md`` §9.5) predicts that the gap between the best pretrained and
the best static system *widens* with granularity: gap(T1) < gap(T2) < gap(T3).
The best systems are chosen by the pre-registered rule (``D07``): the highest
**T2 hi-en MRR** within the static family ``{w2v, ft}`` and within the
pretrained family ``{labse, me5}``.  Controls (``muril``, ``ft_ref``) are never
eligible.

Everything here reads ``results/per_item/``; no retrieval is re-run, so no
logged number can change.  For each task the gap is the difference in top-1
accuracy (P@1 for T1, Acc@1 for T2, Recall@1 for T3) between the two selected
systems, computed with a **paired** bootstrap over the same queries.

Adjacent differences (gap(T2) - gap(T1), gap(T3) - gap(T2)) cannot be paired at
the item level because the three tasks have different query sets (words,
sentences, questions).  The interval for each adjacent difference therefore
combines the two tasks' bootstrap gap distributions as independent draws and
says so in the output; it is a conservative, unpaired combination of two paired
gaps, not a paired test across tasks.

The verdict written to ``results/analysis/hypotheses.csv`` follows the rule in
``AGENTS.md`` §9.5 and is marked ``draft``; a human approves the final wording.

Usage::

    uv run python analysis/s34_gaps.py
    uv run python analysis/s34_gaps.py --no-plot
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
PLOT_DIR = REPO_ROOT / "results" / "plots"
DEFAULT_CSV = ANALYSIS_DIR / "gaps.csv"
DEFAULT_HYPOTHESES = ANALYSIS_DIR / "hypotheses.csv"

# Pre-registered families (D07).  Controls are deliberately absent.
STATIC_FAMILY = ("w2v", "ft")
PRETRAINED_FAMILY = ("labse", "me5")

# Task -> (per-item setting used for the gap, metric column, plot label).
# T1 uses the common-set CSLS rows (primary, D06/D24); T3 uses direct
# cross-lingual hi-en (not translate-test, which is an extended row).
TASKS = {
    "T1": {"task": "t1_bli", "setting": "hi-en", "label": "T1 lexicon induction (P@1)"},
    "T2": {"task": "t2_flores", "setting": "hi-en", "label": "T2 sentence retrieval (Acc@1)"},
    "T3": {"task": "t3_xquad", "setting": "hi-en", "label": "T3 paragraph retrieval (Recall@1)"},
}
ORDER = ("T1", "T2", "T3")


def load_top1(task: str, system: str, setting: str) -> pd.Series:
    """Return ``query_id -> (rank_of_best_gold <= 1)`` for one logged run."""
    path = PER_ITEM_DIR / f"{task}__{system}__{setting}.csv"
    if not path.exists():
        raise SystemExit(f"{path} does not exist; the run has not been logged")
    frame = pd.read_csv(path, keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    series = pd.Series((ranks <= 1).to_numpy(dtype=float), index=frame["query_id"].astype(str), name=system)
    if not series.index.is_unique:
        raise SystemExit(f"{path} has duplicate query ids")
    return series


def aligned_top1(task: str, setting: str, systems: list[str]) -> pd.DataFrame:
    """Return a ``queries x systems`` top-1 frame over the shared query set."""
    columns = {system: load_top1(task, system, setting) for system in systems}
    frame = pd.DataFrame(columns)
    if frame.isna().any().any():
        missing = {name: int(frame[name].isna().sum()) for name in frame if frame[name].isna().any()}
        raise SystemExit(f"{task}/{setting}: systems scored different query sets: {missing}")
    return frame


def select_best(task: str, setting: str, family: tuple[str, ...]) -> tuple[str, dict[str, float]]:
    """Return the family member with the highest T2 hi-en MRR (D07), and every MRR.

    The rule is evaluated on **T2 hi-en MRR** regardless of which task the gap is
    later measured on, which is what makes the selection independent of the gap
    being calculated.
    """
    mrr = {}
    for system in family:
        frame = pd.read_csv(PER_ITEM_DIR / f"t2_flores__{system}__hi-en.csv", keep_default_na=False)
        ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").to_numpy(dtype=float)
        mrr[system] = float(np.mean(1.0 / ranks))
    best = max(family, key=lambda name: mrr[name])
    return best, mrr


def gap_samples(pretrained: pd.Series, static: pd.Series, *, n: int, seed: int) -> np.ndarray:
    """Return the ``n`` paired-bootstrap draws of ``mean(pretrained) - mean(static)``.

    ``pretrained`` and ``static`` must be aligned per query (same index).  The
    same resampled item indices are applied to both, which preserves the
    pairing exactly as :func:`src.metrics.paired_bootstrap_diff` does.
    """
    a = pretrained.to_numpy(dtype=float)
    b = static.to_numpy(dtype=float)
    if a.shape != b.shape:
        raise ValueError("pretrained and static must be aligned")
    rng = np.random.default_rng(seed)
    diff = a - b
    indices = rng.integers(0, diff.size, size=(n, diff.size))
    return diff[indices].mean(axis=1)


def task_gap(task_key: str, pretrained: str, static: str, *, n: int, seed: int) -> dict:
    """Compute one task's point gap, paired CI and bootstrap draws."""
    spec = TASKS[task_key]
    frame = aligned_top1(spec["task"], spec["setting"], [pretrained, static])
    mean, low, high, _ = paired_bootstrap_diff(
        frame[pretrained].to_numpy(), frame[static].to_numpy(), n=n, seed=seed
    )
    draws = gap_samples(frame[pretrained], frame[static], n=n, seed=seed)
    return {
        "task": task_key,
        "metric_task": spec["task"],
        "setting": spec["setting"],
        "best_pretrained": pretrained,
        "best_static": static,
        "n_items": int(len(frame)),
        "pretrained_top1": float(frame[pretrained].mean()),
        "static_top1": float(frame[static].mean()),
        "gap": mean,
        "ci_low": low,
        "ci_high": high,
        "draws": draws,
    }


def adjacent_difference(first: dict, second: dict, *, alpha: float = 0.05) -> dict:
    """Return ``gap(second) - gap(first)`` with an independent-draws interval.

    The two tasks have different query sets, so the difference is not paired at
    the item level; this combines the two bootstrap gap distributions as
    independent resamples, which is the conservative choice.
    """
    difference = second["draws"] - first["draws"]
    low, high = np.percentile(difference, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    excludes_zero = low > 0.0 or high < 0.0
    return {
        "comparison": f"{second['task']}_minus_{first['task']}",
        "value": second["gap"] - first["gap"],
        "ci_low": float(low),
        "ci_high": float(high),
        "excludes_zero": bool(excludes_zero),
        "method": "unpaired_combination_of_paired_gaps",
    }


def verdict(gaps: dict[str, float], adjacent: list[dict]) -> str:
    """Apply the H1 decision rule (``AGENTS.md`` §9.5) and return the verdict.

    * supported: the ordering gap(T1) < gap(T2) < gap(T3) holds **and** both
      adjacent differences exclude 0;
    * partially supported: only the ordering holds;
    * not supported: the ordering fails.
    """
    ordered = gaps["T1"] < gaps["T2"] < gaps["T3"]
    both_significant = all(item["excludes_zero"] for item in adjacent)
    if ordered and both_significant:
        return "supported"
    if ordered:
        return "partially supported"
    return "not supported"


def pairing_grid(*, n: int, seed: int) -> pd.DataFrame:
    """Return the full 2x2 grid of static x pretrained gaps for every task.

    The D07 rule picks one system per family, but the T1/T2 static choice is a
    near-tie (w2v and ft differ by ~0.0005 MRR on T2), so the gap is also
    reported for every pairing to show that the conclusion does not depend on
    that coin flip.
    """
    rows = []
    for task_key in ORDER:
        spec = TASKS[task_key]
        frame = aligned_top1(spec["task"], spec["setting"], list(STATIC_FAMILY + PRETRAINED_FAMILY))
        for static in STATIC_FAMILY:
            for pretrained in PRETRAINED_FAMILY:
                mean, low, high, _ = paired_bootstrap_diff(
                    frame[pretrained].to_numpy(), frame[static].to_numpy(), n=n, seed=seed
                )
                rows.append(
                    {
                        "task": task_key,
                        "pretrained": pretrained,
                        "static": static,
                        "n_items": int(len(frame)),
                        "gap": mean,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    return pd.DataFrame(rows)


def translate_test_note(*, n: int, seed: int) -> list[dict]:
    """Return T3 translate-test gaps (extended rows), kept out of the H1 verdict.

    D40/D41 keep ``extended`` rows out of the family comparison, but X2.2 showed
    translate-test collapses the family difference on T3, which would change the
    H1 reading if it were pooled.  It is reported separately so the reader can
    see both.
    """
    rows = []
    for pretrained in PRETRAINED_FAMILY:
        for static in STATIC_FAMILY:
            tt_pre = f"{pretrained}-tt"
            tt_static = f"{static}-tt"
            setting = "hi-en_tt"
            path_pre = PER_ITEM_DIR / f"t3_xquad__{tt_pre}__{setting}.csv"
            path_static = PER_ITEM_DIR / f"t3_xquad__{tt_static}__{setting}.csv"
            if not path_pre.exists() or not path_static.exists():
                continue
            pre = load_top1("t3_xquad", tt_pre, setting)
            sta = load_top1("t3_xquad", tt_static, setting)
            joined = pd.concat([pre, sta], axis=1, join="inner")
            if joined.isna().any().any():
                continue
            mean, low, high, _ = paired_bootstrap_diff(
                joined[tt_pre].to_numpy(), joined[tt_static].to_numpy(), n=n, seed=seed
            )
            rows.append(
                {
                    "task": "T3_tt",
                    "pretrained": tt_pre,
                    "static": tt_static,
                    "n_items": int(len(joined)),
                    "gap": mean,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return rows


def make_plot(gaps: pd.DataFrame, grid: pd.DataFrame, path: Path) -> None:
    """Write the gap-by-granularity figure (PDF and PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    label_map = {key: TASKS[key]["label"] for key in ORDER}
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))

    axis = axes[0]
    positions = np.arange(len(gaps))
    values = gaps["gap"].to_numpy()
    low = values - gaps["ci_low"].to_numpy()
    high = gaps["ci_high"].to_numpy() - values
    axis.bar(positions, values, color="#4c72b0")
    axis.errorbar(positions, values, yerr=[low, high], fmt="none", ecolor="black", capsize=4)
    axis.axhline(0.0, color="grey", linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels([label_map[key] for key in gaps["task"]], fontsize=8)
    axis.set_ylabel("top-1 gap (pretrained - static)")
    axis.set_title("Pre-registered best-system gap")

    axis = axes[1]
    colors = {"w2v": "#4c72b0", "ft": "#dd8452"}
    for static in STATIC_FAMILY:
        for pretrained, style in zip(PRETRAINED_FAMILY, ("-o", "--s")):
            block = grid[(grid["static"] == static) & (grid["pretrained"] == pretrained)]
            if block.empty:
                continue
            block = block.set_index("task").loc[[key for key in ORDER if key in block["task"].values]]
            x = np.arange(len(block))
            axis.errorbar(
                x,
                block["gap"].to_numpy(),
                yerr=[
                    block["gap"].to_numpy() - block["ci_low"].to_numpy(),
                    block["ci_high"].to_numpy() - block["gap"].to_numpy(),
                ],
                fmt=style,
                color=colors[static],
                capsize=3,
                label=f"{pretrained} - {static}",
            )
    axis.axhline(0.0, color="grey", linewidth=0.8)
    axis.set_xticks(np.arange(len(ORDER)))
    axis.set_xticklabels([label_map[key].split(" (")[0] for key in ORDER], fontsize=8)
    axis.set_ylabel("top-1 gap")
    axis.set_title("All four pairings")
    axis.legend(fontsize=7, frameon=False)

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Compute the gaps, the adjacent differences, the grid and the verdict."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--hypotheses", type=Path, default=DEFAULT_HYPOTHESES)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    best_static, static_mrr = select_best("T2", "hi-en", STATIC_FAMILY)
    best_pretrained, pretrained_mrr = select_best("T2", "hi-en", PRETRAINED_FAMILY)
    print("D07 selection (T2 hi-en MRR):")
    print(f"  static     {static_mrr}  -> {best_static}")
    print(f"  pretrained {pretrained_mrr}  -> {best_pretrained}")

    results = {}
    for index, task_key in enumerate(ORDER):
        results[task_key] = task_gap(
            task_key, best_pretrained, best_static, n=args.n_boot, seed=args.seed + index
        )

    adjacent = [
        adjacent_difference(results["T1"], results["T2"]),
        adjacent_difference(results["T2"], results["T3"]),
    ]
    gaps = {key: results[key]["gap"] for key in ORDER}
    decision = verdict(gaps, adjacent)

    table = pd.DataFrame(
        [{k: v for k, v in row.items() if k != "draws"} for row in results.values()]
    )
    table = table[
        [
            "task",
            "metric_task",
            "setting",
            "best_pretrained",
            "best_static",
            "n_items",
            "pretrained_top1",
            "static_top1",
            "gap",
            "ci_low",
            "ci_high",
        ]
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"\nwrote {args.output}")

    grid = pairing_grid(n=args.n_boot, seed=args.seed)
    grid_path = args.output.with_name("gaps_grid.csv")
    grid.to_csv(grid_path, index=False)
    print(f"wrote {grid_path}")

    print("\n### Gap by granularity (best pretrained - best static)")
    print(table[["task", "best_pretrained", "best_static", "n_items", "pretrained_top1", "static_top1", "gap", "ci_low", "ci_high"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n### Adjacent differences (unpaired combination of the paired gaps)")
    for item in adjacent:
        print(
            f"  {item['comparison']}: {item['value']:+.4f} "
            f"[{item['ci_low']:+.4f}, {item['ci_high']:+.4f}] "
            f"excludes_zero={item['excludes_zero']}"
        )

    print(f"\nH1 verdict: {decision}")

    verdict_path = args.output.with_name("gaps_verdict.json")
    verdict_path.write_text(
        json.dumps(
            {
                "verdict": decision,
                "gaps": {key: round(gaps[key], 4) for key in ORDER},
                "ordered": bool(gaps["T1"] < gaps["T2"] < gaps["T3"]),
                "adjacent": adjacent,
                "best_static": best_static,
                "best_pretrained": best_pretrained,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {verdict_path}")

    if not args.no_plot:
        plot_path = PLOT_DIR / "gap_by_granularity"
        make_plot(table, grid, plot_path)
        print(f"wrote {plot_path}.pdf and {plot_path}.png")

    tt_rows = translate_test_note(n=args.n_boot, seed=args.seed)
    if tt_rows:
        tt = pd.DataFrame(tt_rows)
        tt_path = args.output.with_name("gaps_translate_test.csv")
        tt.to_csv(tt_path, index=False)
        print(f"\nwrote {tt_path} (T3 translate-test, extended rows, not in the verdict)")

    # Append the H1 row to the hypothesis table draft (S41 fills the rest).
    existing = pd.DataFrame()
    if args.hypotheses.exists():
        existing = pd.read_csv(args.hypotheses, keep_default_na=False)
        existing = existing[existing["hypothesis"] != "H1"]
    row = pd.DataFrame(
        [
            {
                "hypothesis": "H1",
                "verdict": decision,
                "gap_T1": round(gaps["T1"], 4),
                "gap_T2": round(gaps["T2"], 4),
                "gap_T3": round(gaps["T3"], 4),
                "detail": json.dumps(
                    {
                        "ordering": "gap(T1) < gap(T2) < gap(T3)",
                        "ordered": bool(gaps["T1"] < gaps["T2"] < gaps["T3"]),
                        "best_static": best_static,
                        "best_pretrained": best_pretrained,
                        "adjacent": adjacent,
                        "status": "draft, human wording required",
                    }
                ),
            }
        ]
    )
    combined = pd.concat([existing, row], ignore_index=True)
    args.hypotheses.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.hypotheses, index=False)
    print(f"wrote {args.hypotheses} (H1 row, draft)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
