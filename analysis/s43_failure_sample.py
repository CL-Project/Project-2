"""S43: export the failures for manual taxonomy labelling (RQ2 core).

The manual failure taxonomy is the centrepiece of RQ2.  This script prepares the
labelling file; it does **not** label anything (``AGENTS.md`` §3: taxonomy labels
are human-owned).  It selects the best static and best pretrained system by the
pre-registered rule (D07), finds each system's top-1 failures, samples them with
the global seed, and writes one CSV per system plus a shared overlap file.

For each failure the CSV carries the text a labeller needs:

``item_id, task, system, query_hi, gold_en, retrieved_en, gold_rank,
sim_gold, sim_retrieved`` plus the four empty label columns
``primary_label, secondary_label, notes, annotator``.

The score columns come from the logged per-item files where available.  Those
files store ranks, not similarities, so ``sim_gold``/``sim_retrieved`` are filled
from the cached embeddings when they are present on disk, and left empty (not
guessed) otherwise; the text and the gold rank, which are what the labelling
actually needs, are always filled.

Sample size: 50 T2 hi-en failures and 25 T3 hi-en failures per system (seed 42),
or all failures when there are fewer.  A 20-item overlap set is drawn from the
union of the two systems' failures so both annotators can label it and a Cohen's
kappa can be computed (S44).

Usage::

    uv run python analysis/s43_failure_sample.py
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

from src.tasks import parallel, xquad  # noqa: E402

PER_ITEM_DIR = REPO_ROOT / "results" / "per_item"
FLORES_DIR = REPO_ROOT / "data" / "raw" / "flores"
XQUAD_DIR = REPO_ROOT / "data" / "raw" / "xquad"
PROCESSED = REPO_ROOT / "data" / "processed"
TAXONOMY_DIR = REPO_ROOT / "analysis" / "taxonomy"
EMBEDDINGS = REPO_ROOT / "data" / "vectors" / "embeddings"

STATIC_FAMILY = ("w2v", "ft")
PRETRAINED_FAMILY = ("labse", "me5")
SEED = 42
T2_SAMPLE = 50
T3_SAMPLE = 25
OVERLAP_SIZE = 20

LABEL_COLUMNS = ["primary_label", "secondary_label", "notes", "annotator"]


def best_systems() -> tuple[str, str]:
    """Return ``(best_static, best_pretrained)`` by the T2 hi-en MRR rule (D07)."""

    def best(family: tuple[str, ...]) -> str:
        scores = {}
        for system in family:
            frame = pd.read_csv(PER_ITEM_DIR / f"t2_flores__{system}__hi-en.csv", keep_default_na=False)
            ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").to_numpy(dtype=float)
            scores[system] = float(np.mean(1.0 / ranks))
        return max(family, key=lambda name: scores[name])

    return best(STATIC_FAMILY), best(PRETRAINED_FAMILY)


def flores_index() -> dict[str, dict]:
    """Return ``pair_id -> {hi, en}`` for the pooled FLORES sentences."""
    pairs = parallel.load_flores_pairs(FLORES_DIR, splits=("dev", "devtest"))
    return {pair.pair_id: {"hi": pair.hi, "en": pair.en} for pair in pairs}


def xquad_index() -> dict[str, dict]:
    """Return ``qid -> {question_hi, gold_pid, gold_en}`` for T3 hi-en."""
    data = xquad.load_xquad(XQUAD_DIR, expected_questions=1190, expected_paragraphs=240)
    paragraphs = {paragraph.pid: paragraph for paragraph in data.paragraphs}
    index = {}
    for question in data.questions:
        pid = f"{xquad.GOLD_PID_PREFIX}{question.paragraph_id:03d}"
        index[question.qid] = {
            "question_hi": question.question_hi,
            "gold_pid": pid,
            "gold_en": paragraphs[pid].text_en if pid in paragraphs else "",
        }
    return index


def pool_text_by_pid(language: str) -> dict[str, str]:
    """Return ``pid -> text`` for a T3 candidate pool."""
    paragraphs = xquad.read_pool(PROCESSED / f"t3_pool_{language}.jsonl")
    return {paragraph.pid: paragraph.text for paragraph in paragraphs}


def load_similarities(system: str, task: str, setting: str) -> pd.DataFrame | None:
    """Return ``query_id -> sim_gold, sim_retrieved`` from cached embeddings, if present.

    The per-item files hold ranks only, so similarities are recomputed from the
    cache when it exists.  A missing cache returns ``None`` and the columns are
    left empty rather than fabricated.
    """
    if system not in ("labse", "me5", "muril"):
        return None
    if task == "t2_flores":
        query_path = EMBEDDINGS / system / "flores_hi.npy"
        doc_path = EMBEDDINGS / system / "flores_en.npy"
    else:
        query_path = EMBEDDINGS / system / "t3_xquad_hi_query.npy"
        doc_path = EMBEDDINGS / system / "t3_xquad_en_passage.npy"
    if not query_path.exists() or not doc_path.exists():
        return None
    queries = np.load(query_path)
    documents = np.load(doc_path)
    frame = pd.read_csv(PER_ITEM_DIR / f"{task}__{system}__{setting}.csv", keep_default_na=False)
    frame["query_id"] = frame["query_id"].astype(str)

    if task == "t2_flores":
        id_to_pos = {pair_id: index for index, pair_id in enumerate(flores_index())}
    else:
        pool = xquad.read_pool(PROCESSED / "t3_pool_en.jsonl")
        id_to_pos = {paragraph.pid: index for index, paragraph in enumerate(pool)}

    rows = []
    for _, row in frame.iterrows():
        query_position = id_to_pos.get(row["query_id"])
        gold_ids = row["gold_ids"] if isinstance(row["gold_ids"], list) else json.loads(row["gold_ids"])
        gold_positions = [id_to_pos[pid] for pid in gold_ids if pid in id_to_pos]
        if query_position is None or not gold_positions:
            rows.append({"query_id": row["query_id"], "sim_gold": np.nan, "sim_retrieved": np.nan})
            continue
        scores = documents @ queries[query_position]
        best = int(np.argmax(scores))
        rows.append(
            {
                "query_id": row["query_id"],
                "sim_gold": float(max(scores[position] for position in gold_positions)),
                "sim_retrieved": float(scores[best]),
            }
        )
    return pd.DataFrame(rows)


def sample_failures(
    system: str,
    task: str,
    setting: str,
    *,
    n_sample: int,
    seed: int,
    corpus: dict[str, dict],
    pool_text: dict[str, str] | None,
    similarities: pd.DataFrame | None,
) -> pd.DataFrame:
    """Return the sampled top-1 failures of one system on one task."""
    frame = pd.read_csv(PER_ITEM_DIR / f"{task}__{system}__{setting}.csv", keep_default_na=False)
    ranks = pd.to_numeric(frame["rank_of_best_gold"], errors="raise").astype(int)
    failures = frame[ranks > 1].copy()
    if failures.empty:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    if len(failures) > n_sample:
        index = rng.permutation(len(failures))[:n_sample]
        failures = failures.iloc[index]

    sim_map = {}
    if similarities is not None:
        sim_map = similarities.set_index("query_id").to_dict(orient="index")

    rows = []
    for _, row in failures.iterrows():
        item_id = str(row["query_id"])
        gold_ids = row["gold_ids"] if isinstance(row["gold_ids"], list) else json.loads(row["gold_ids"])
        if task == "t2_flores":
            record = corpus.get(item_id, {})
            query_hi = record.get("hi", "")
            gold_en = record.get("en", "")
            retrieved_en = ""  # reconstructed below when embeddings exist
        else:
            record = corpus.get(item_id, {})
            query_hi = record.get("question_hi", "")
            gold_en = record.get("gold_en", "")
            retrieved_en = ""
        sims = sim_map.get(item_id, {})
        rows.append(
            {
                "item_id": item_id,
                "task": task,
                "system": system,
                "query_hi": query_hi,
                "gold_en": gold_en,
                "retrieved_en": retrieved_en,
                "gold_rank": int(row["rank_of_best_gold"]),
                "sim_gold": sims.get("sim_gold", ""),
                "sim_retrieved": sims.get("sim_retrieved", ""),
                **{column: "" for column in LABEL_COLUMNS},
            }
        )
    return pd.DataFrame(rows)


def fill_retrieved_text(
    samples: pd.DataFrame,
    system: str,
    task: str,
    *,
    corpus: dict[str, dict],
    pool_text: dict[str, str] | None,
) -> pd.DataFrame:
    """Fill ``retrieved_en`` from cached embeddings when they are available.

    Falls back to a clear placeholder (never a guess) when the cache is absent.
    """
    samples = samples.copy()
    if system not in ("labse", "me5", "muril"):
        samples["retrieved_en"] = "(static system: retrieved id not stored in per-item file)"
        return samples

    if task == "t2_flores":
        query_path = EMBEDDINGS / system / "flores_hi.npy"
        doc_path = EMBEDDINGS / system / "flores_en.npy"
    else:
        query_path = EMBEDDINGS / system / "t3_xquad_hi_query.npy"
        doc_path = EMBEDDINGS / system / "t3_xquad_en_passage.npy"
    if not query_path.exists() or not doc_path.exists():
        samples["retrieved_en"] = "(cache absent: retrieved text not reconstructed)"
        return samples

    queries = np.load(query_path)
    documents = np.load(doc_path)
    if task == "t2_flores":
        ids = list(corpus)
        id_to_pos = {pair_id: index for index, pair_id in enumerate(ids)}
        texts = [corpus[pair_id]["en"] for pair_id in ids]
    else:
        pool = xquad.read_pool(PROCESSED / "t3_pool_en.jsonl")
        ids = [paragraph.pid for paragraph in pool]
        id_to_pos = {pid: index for index, pid in enumerate(ids)}
        texts = [paragraph.text for paragraph in pool]

    retrieved = []
    for _, row in samples.iterrows():
        position = id_to_pos.get(str(row["item_id"]))
        if position is None:
            retrieved.append("(query id not found in the pool)")
            continue
        best = int(np.argmax(documents @ queries[position]))
        retrieved.append(texts[best])
    samples["retrieved_en"] = retrieved
    return samples


def build_overlap(tables: dict[str, pd.DataFrame], *, seed: int, size: int = OVERLAP_SIZE) -> pd.DataFrame:
    """Return a shared overlap file of items that at least two systems failed.

    Both annotators label this file independently first, and the S44 step computes
    Cohen's kappa on it.  The set is drawn from queries that appear in more than
    one system's sample, so the two humans label the *same* items rather than
    disjoint rows.
    """
    if not tables:
        return pd.DataFrame()
    combined = pd.concat(tables.values(), ignore_index=True)
    counts = combined.groupby(["task", "item_id"]).size().rename("n_systems").reset_index()
    shared = counts[counts["n_systems"] >= 2][["task", "item_id"]]
    rng = np.random.default_rng(seed)
    if len(shared) >= size:
        shared = shared.iloc[rng.permutation(len(shared))[:size]]
        merged = shared.merge(combined.drop_duplicates(["task", "item_id"]), on=["task", "item_id"], how="left")
        merged["shared_between"] = "two_or_more_systems"
        return merged
    # Fewer shared failures than needed (the two systems' failure sets can barely
    # overlap, which is itself a finding).  Draw from the union so the annotators
    # still have a shared file, and label the fallback explicitly.
    union = combined.drop_duplicates(["task", "item_id"]).reset_index(drop=True)
    chosen = union.iloc[rng.permutation(len(union))[:size]].copy()
    chosen["shared_between"] = f"fallback_union_draw ({len(shared)} truly shared)"
    return chosen


def main(argv: list[str] | None = None) -> int:
    """Write the per-system failure samples and the shared overlap file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=TAXONOMY_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--t2-sample", type=int, default=T2_SAMPLE)
    parser.add_argument("--t3-sample", type=int, default=T3_SAMPLE)
    args = parser.parse_args(argv)

    best_static, best_pretrained = best_systems()
    systems = {"static": best_static, "pretrained": best_pretrained}
    print(f"best static = {best_static}, best pretrained = {best_pretrained} (D07)")

    flores = flores_index()
    t3 = xquad_index()
    pool_en = pool_text_by_pid("en")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tables = {}
    for label, system in systems.items():
        for task, setting, n_sample, corpus, pool_text in (
            ("t2_flores", "hi-en", args.t2_sample, flores, None),
            ("t3_xquad", "hi-en", args.t3_sample, t3, pool_en),
        ):
            similarities = load_similarities(system, task, setting)
            sample = sample_failures(
                system,
                task,
                setting,
                n_sample=n_sample,
                seed=args.seed,
                corpus=corpus,
                pool_text=pool_text,
                similarities=similarities,
            )
            if sample.empty:
                print(f"{system} {task}: no top-1 failures (all correct); nothing to sample")
                continue
            sample = fill_retrieved_text(sample, system, task, corpus=corpus, pool_text=pool_text)
            key = f"{system}__{task}"
            tables[key] = sample
            path = args.output_dir / f"failures_{system}__{task}.csv"
            sample.to_csv(path, index=False)
            print(f"wrote {path} ({len(sample)} failures)")

    overlap = build_overlap(tables, seed=args.seed)
    if not overlap.empty:
        overlap_path = args.output_dir / "overlap_for_kappa.csv"
        overlap.to_csv(overlap_path, index=False)
        print(f"wrote {overlap_path} ({len(overlap)} items for both annotators)")
    else:
        print("no failures at all: the systems are perfect on these tasks, so there is nothing to label")

    print(
        "\nNext (human step, S44): label each row with a primary and optional secondary\n"
        "category from the twelve-category codebook in PLAN S44, fill `annotator`, and\n"
        "label overlap_for_kappa.csv independently before the rest."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
