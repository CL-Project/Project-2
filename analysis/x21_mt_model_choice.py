"""X2.1: choose the translation model on FLORES **dev** only.

D42 allows FLORES ``dev`` rows to select the MT model and requires reports to use
``devtest`` or pooled out-of-fold scores.  This script therefore does the
selection and the report in separate columns and never looks at devtest when
choosing.

FLORES is NLLB's own training/benchmark data, so an NLLB win here is optimistic
and the report must say so.  The XQuAD scores are a further, independent check,
but the checklist makes them diagnostic only: the model is chosen on FLORES dev.

Usage::

    uv run python analysis/x21_mt_model_choice.py                    # all configured models
    uv run python analysis/x21_mt_model_choice.py --models opus nllb600m
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import mt  # noqa: E402
from src.tasks import parallel, xquad  # noqa: E402

PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUT_DIR = REPO_ROOT / "results" / "analysis"
FLORES = REPO_ROOT / "data" / "raw" / "flores"


def flores_by_split() -> pd.DataFrame:
    """Return ``pair_id, split, hi, en`` for the pooled FLORES pairs."""
    pairs = parallel.load_flores_pairs(FLORES, splits=("dev", "devtest"))
    return pd.DataFrame(
        [{"pair_id": pair.pair_id, "split": pair.split, "hi": pair.hi, "en": pair.en} for pair in pairs]
    )


def xquad_questions() -> pd.DataFrame:
    """Return ``qid, hi, en`` for the XQuAD questions."""
    data = xquad.load_xquad(
        REPO_ROOT / "data" / "raw" / "xquad", expected_questions=1190, expected_paragraphs=240
    )
    return pd.DataFrame([{"qid": item.qid, "hi": item.question_hi, "en": item.question_en} for item in data.questions])


def chrf_plus_plus(hypotheses: list[str], references: list[str]) -> tuple[float, np.ndarray]:
    """Return the corpus chrF++ and the per-segment scores."""
    import sacrebleu

    corpus = sacrebleu.CHRF(word_order=2).corpus_score(hypotheses, [references]).score
    per_segment = np.asarray(
        [
            sacrebleu.sentence_chrf(hypothesis, [reference], word_order=2).score
            for hypothesis, reference in zip(hypotheses, references)
        ]
    )
    return float(corpus), per_segment


def translate(model: str, texts: list[str], cache_path: Path) -> tuple[list[str], float]:
    """Translate through the per-model cache and return ``(translations, seconds)``."""
    started = time.perf_counter()
    translations = mt.translate_cached(texts, cache_path, model=model)
    return translations, time.perf_counter() - started


def main(argv: list[str] | None = None) -> int:
    """Score every model on FLORES dev/devtest and on XQuAD, then write the table."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--models", nargs="+", default=None, help="model names (default: every model in configs/models.yaml)"
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--skip-xquad", action="store_true", help="score FLORES only")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = args.models or mt.available_models()
    flores = flores_by_split()
    dev = flores[flores.split == "dev"].reset_index(drop=True)
    devtest = flores[flores.split == "devtest"].reset_index(drop=True)
    questions = None if args.skip_xquad else xquad_questions()
    print(f"FLORES dev={len(dev)} devtest={len(devtest)}" + ("" if questions is None else f" XQuAD={len(questions)}"))

    rows = []
    opus_translations: list[str] | None = None
    for model in models:
        name = "opus" if model in (None, "opus") else model
        cache = mt.variant_cache_path(PROCESSED / "flores_hi2en.tsv", name)
        started = time.perf_counter()
        dev_translations, _ = translate(name, dev["hi"].tolist(), cache)
        dev_corpus, dev_segments = chrf_plus_plus(dev_translations, dev["en"].tolist())

        devtest_translations, _ = translate(name, devtest["hi"].tolist(), cache)
        devtest_corpus, devtest_segments = chrf_plus_plus(devtest_translations, devtest["en"].tolist())

        row = {
            "model": name,
            "family": mt.resolve_settings(name)["family"],
            "flores_dev_chrf": dev_corpus,
            "flores_dev_median": float(np.median(dev_segments)),
            "flores_devtest_chrf": devtest_corpus,
            "flores_devtest_median": float(np.median(devtest_segments)),
            # Selection metric: dev only (D42).
            "selected_on": "flores_dev_chrf",
        }

        if questions is not None:
            xquad_cache = mt.variant_cache_path(PROCESSED / "xquad_hi2en.tsv", name)
            xquad_translations, _ = translate(name, questions["hi"].tolist(), xquad_cache)
            xquad_corpus, xquad_segments = chrf_plus_plus(xquad_translations, questions["en"].tolist())
            row["xquad_chrf"] = xquad_corpus
            row["xquad_median"] = float(np.median(xquad_segments))
            # Diagnostic only: how many translations are identical to opus's?
            # Needs opus to have run; with --models excluding it the column is absent.
            if name == "opus":
                opus_translations = xquad_translations
            elif opus_translations is not None:
                same = sum(a == b for a, b in zip(xquad_translations, opus_translations))
                row["xquad_identical_to_opus"] = round(same / max(1, len(xquad_translations)), 4)

        row["runtime_s"] = round(time.perf_counter() - started, 1)
        rows.append(row)
        print(
            f"{name:12s} dev chrF++={dev_corpus:6.2f}  devtest={devtest_corpus:6.2f}"
            + (f"  xquad={row['xquad_chrf']:6.2f}" if "xquad_chrf" in row else "")
            + f"  [{row['runtime_s']}s]"
        )

    table = pd.DataFrame(rows).sort_values("flores_dev_chrf", ascending=False)
    path = args.output_dir / "x21_mt_model_choice.csv"
    table.to_csv(path, index=False)
    print(f"\nwrote {path}")

    best = table.iloc[0]
    print(
        f"\nselected on FLORES dev: **{best['model']}** "
        f"(dev chrF++ {best['flores_dev_chrf']:.2f}, devtest {best['flores_devtest_chrf']:.2f})"
    )
    opus = table[table.model == "opus"]
    if not opus.empty and best["model"] != "opus":
        gain = best["flores_dev_chrf"] - float(opus["flores_dev_chrf"].iloc[0])
        print(f"gain over opus on dev: {gain:+.2f} chrF++")
    summary = {
        "selection_metric": "flores_dev_chrf (D42: dev selects, devtest reports)",
        "selected": str(best["model"]),
        "rows": rows,
    }
    (args.output_dir / "x21_mt_model_choice.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
