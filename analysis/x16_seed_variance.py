"""X1.6: how much do the static numbers move between training seeds?

D09 promised to report the run-to-run spread instead of claiming bit-exact
reproduction, because gensim with ``workers=8`` is not deterministic.  The report
says the spread is not yet quantified.  This script quantifies it: for each seed
43-45 it re-runs T1 ``hi-en`` and T3 ``hi-en`` against that seed's own
``--static-root``, and reports the range across seeds next to the frozen seed-42
value.

The spread is also the **effect-size floor**: a tuning gain smaller than the
seed-to-seed range must not be reported as a gain (checklist, Ground rules).

Usage (after ``analysis/x16_train_seeds.sh``)::

    uv run python analysis/x16_seed_variance.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
DEFAULT_SEEDS = (43, 44, 45)
SYSTEMS = ("w2v", "ft")
T1_SETTING = "hi-en"
T3_SETTING = "hi-en"
RUNS = (
    ("t1_bli", "P@1"),
    ("t1_bli", "P@5"),
    ("t3_xquad", "Recall@1"),
    ("t3_xquad", "MRR"),
)


def root_for(seed: int) -> Path:
    """Return the static root a seed was trained into."""
    return Path.home() / f"x16-seed-{seed}"


def run_eval(seed: int, system: str, task: str, *, results_dir: Path, force: bool = False) -> None:
    """Run one ``run_eval.py`` invocation for a seed root."""
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_eval.py"),
        "--task",
        task,
        "--system",
        system,
        "--settings",
        T1_SETTING if task == "t1_bli" else T3_SETTING,
        "--static-root",
        str(root_for(seed)),
        "--tag",
        f"seed{seed}",
        "--track",
        "tuned",
        "--results-dir",
        str(results_dir),
        "--log-level",
        "WARNING",
    ]
    if force:
        command.append("--force")
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def collect(results_dir: Path) -> pd.DataFrame:
    """Read the seed-variance rows back out of ``results.csv``.

    The rows carry a tagged system id (``w2v-seed43``); the untagged base system
    is what the summary groups by, so it is renamed into ``system`` rather than
    left in a separate column.
    """
    frame = pd.read_csv(results_dir / "results.csv", dtype=str, keep_default_na=False)
    rows = frame[frame["system"].str.contains("-seed", regex=False, na=False)]
    rows = rows[rows["metric"].isin([metric for _, metric in RUNS])]
    # Keep the primary settings only: T1 also logs `hi-en_cos` (secondary cosine
    # retrieval) and `hi-en_cov` (coverage view), which are different metrics.
    rows = rows[rows["setting"].isin([T1_SETTING, T3_SETTING])]
    rows = rows.assign(
        system=rows["system"].str.split("-").str[0],
        seed=rows["system"].str.extract(r"-seed(\d+)")[0].astype(int),
    )
    return rows[["system", "seed", "task", "setting", "metric", "value", "ci_low", "ci_high"]]


def frozen_values() -> pd.DataFrame:
    """Return the frozen seed-42 rows for the same runs.

    ``results.csv`` is append-only and a handful of frozen rows were logged more
    than once, so the *last* row per (system, task, setting, metric) is the one
    that stands, exactly as ``make_table.py`` treats it.
    """
    frame = pd.read_csv(REPO_ROOT / "results" / "results.csv", dtype=str, keep_default_na=False)
    frame = frame[frame["system"].isin(SYSTEMS)]
    wanted = {(task, metric) for task, metric in RUNS}
    frame = frame[[(task, metric) in wanted for task, metric in zip(frame["task"], frame["metric"])]]
    frame = frame[frame["setting"].isin([T1_SETTING, T3_SETTING])]
    frame = frame.drop_duplicates(["system", "task", "setting", "metric"], keep="last")
    return frame.assign(seed=42)[["system", "seed", "task", "setting", "metric", "value", "ci_low", "ci_high"]]


def main(argv: list[str] | None = None) -> int:
    """Run the seed evaluations, then summarise the spread."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    parser.add_argument("--results-dir", type=Path, default=OUTPUT_DIR / "x16_seed_results")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--skip-runs", action="store_true", help="summarise existing rows without running anything")
    parser.add_argument("--force", action="store_true", help="ignore cached CSLS and encoder state")
    args = parser.parse_args(argv)

    missing = [seed for seed in args.seeds if not any(root_for(seed).glob("*.kv"))]
    if missing and not args.skip_runs:
        raise SystemExit(f"no trained vectors in {[str(root_for(seed)) for seed in missing]}; run x16_train_seeds.sh")

    if not args.skip_runs:
        for seed in args.seeds:
            for system in args.systems:
                for task in ("t1_bli", "t3_xquad"):
                    print(f"running {system} seed={seed} {task} ...", flush=True)
                    run_eval(seed, system, task, results_dir=args.results_dir, force=args.force)

    rows = collect(args.results_dir)
    if rows.empty:
        raise SystemExit(f"no seed rows in {args.results_dir}")
    table = pd.concat([frozen_values(), rows], ignore_index=True)
    table["value"] = table["value"].astype(float)
    table.to_csv(args.output_dir / "x16_seed_variance_raw.csv", index=False)

    summary = []
    for (system, task, metric), block in table.groupby(["system", "task", "metric"], sort=False):
        perturbed = block[block["seed"] != 42]["value"]
        frozen = block[block["seed"] == 42]["value"]
        summary.append(
            {
                "system": system,
                "task": task,
                "metric": metric,
                "frozen_seed42": float(frozen.iloc[0]) if len(frozen) else float("nan"),
                "seed_mean": float(perturbed.mean()),
                "seed_sd": float(perturbed.std(ddof=1)) if len(perturbed) > 1 else float("nan"),
                "seed_min": float(perturbed.min()),
                "seed_max": float(perturbed.max()),
                "spread": float(perturbed.max() - perturbed.min()),
                "frozen_minus_seed_mean": float(frozen.iloc[0] - perturbed.mean()) if len(frozen) else float("nan"),
            }
        )
    result = pd.DataFrame(summary)
    result.to_csv(args.output_dir / "x16_seed_variance.csv", index=False)
    print("\n" + result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    path = args.output_dir / "x16_seed_variance.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")
    print("\neffect-size floor (max spread over the four runs):", f"{result['spread'].max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
