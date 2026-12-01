"""Train the static word vectors (S19): ``--system {w2v,ft} --lang {hi,en}``.

Four runs in total, always sequential: a fastText run needs a few GB of RAM per
language, so training two at once on a 16 GB laptop is not safe (``AGENTS.md``
§4).  Run this inside tmux under ``systemd-inhibit``::

    systemd-inhibit --what=idle:sleep:handle-lid-switch \\
        uv run python scripts/train_static.py --all

The script is idempotent: an existing model is skipped unless ``--force`` is
passed, so an interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.embeddings import static
from src.seeding import set_global_seed

LOGGER = logging.getLogger("train_static")

SANITY_WORDS = {
    "hi": ["भारत", "दिल्ली", "पानी", "सरकार", "फ़िल्म", "किताब", "साल", "शहर", "माँ", "सड़क"],
    "en": ["india", "delhi", "water", "government", "film", "book", "year", "city", "mother", "road"],
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", choices=sorted(static.SYSTEMS), default=None, help="static family to train")
    parser.add_argument("--lang", choices=sorted(static.LANGUAGES), default=None, help="language to train")
    parser.add_argument("--all", action="store_true", help="train all four (system, language) combinations")
    parser.add_argument(
        "--static-root",
        type=Path,
        default=None,
        help="directory for the trained models (default: data/vectors/static)",
    )
    parser.add_argument("--force", action="store_true", help="retrain even when the model file exists")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override the global seed of configs/tasks.yaml (X1.6 trains 43-45 into separate roots)",
    )
    parser.add_argument(
        "--set",
        nargs="+",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "override one gensim hyperparameter, e.g. --set epochs=10 window=10. "
            "Keys are those of static.training_params; the value is parsed as int, then float, "
            "then left as a string. Used by the X3.1 search, which trains many configurations."
        ),
    )
    parser.add_argument("--sanity", action="store_true", help="print nearest neighbours after training")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    """Parse ``KEY=VALUE`` overrides, coercing to int, then float, then string.

    The search needs to vary ``epochs``, ``min_count``, ``window``, ``negative``,
    ``sample`` and the fastText n-gram range without editing the config for every
    run, and a typo in a key must fail loudly rather than being ignored.
    """
    overrides: dict[str, Any] = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        key, _, raw = item.partition("=")
        key = key.strip()
        if not key:
            raise SystemExit(f"--set has an empty key in {item!r}")
        try:
            value: Any = int(raw)
        except ValueError:
            try:
                value = float(raw)
            except ValueError:
                value = raw
        overrides[key] = value
    return overrides


def apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``config`` with ``overrides`` applied to both model blocks.

    The same override is written to ``word2vec`` and ``fasttext`` so a search
    result carries across both families, which D44 requires ("same config for
    both languages and both models").
    """
    import copy

    if not overrides:
        return config
    updated = copy.deepcopy(config)
    known = (
        set(updated["static"]["word2vec"])
        | set(updated["static"]["fasttext"])
        | {"dim", "vocab_cap"}
        # Sweepable in X3.1 but absent from the frozen config.  gensim's own
        # defaults apply when they are not set, so accepting them here does not
        # change the frozen models: the training_params echo records whatever
        # was actually used.
        | {"sample"}
    )
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise SystemExit(f"--set keys {unknown} are not static hyperparameters; known: {sorted(known)}")
    for key, value in overrides.items():
        if key in {"dim", "vocab_cap"}:
            updated["static"][key] = value
            continue
        updated["static"]["word2vec"][key] = value
        updated["static"]["fasttext"][key] = value
    return updated


def resolve_jobs(args: argparse.Namespace) -> list[tuple[str, str]]:
    """Return the ``(system, lang)`` pairs to train, in a deterministic order."""
    if args.all:
        return [(system, lang) for system in static.SYSTEMS for lang in static.LANGUAGES]
    if args.system is None or args.lang is None:
        raise SystemExit("pass --all, or both --system and --lang")
    return [(args.system, args.lang)]


def main(argv: list[str] | None = None) -> int:
    """Train the requested models and print a summary."""
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(message)s")
    seed = set_global_seed(args.seed)
    config = apply_overrides(static.load_models_config(), parse_overrides(args.set))
    static_root = static.STATIC_ROOT if args.static_root is None else args.static_root
    if args.static_root is not None and static_root.resolve() == static.STATIC_ROOT.resolve():
        raise SystemExit(
            "--static-root points at the frozen data/vectors/static; choose a separate directory "
            "so a search cannot overwrite the frozen vectors (X0.4)"
        )

    summaries = []
    for system, lang in resolve_jobs(args):
        summary = static.train(
            system, lang, seed=seed, config=config, static_root=static_root, force=args.force
        )
        summaries.append(summary)
        LOGGER.info(
            "%s.%s: vocab=%s runtime=%ss",
            system,
            lang,
            summary.get("vocab_size"),
            summary.get("runtime_s"),
        )
        if args.sanity:
            vectors = static.load(system, lang, static_root=static_root)
            neighbours = static.nearest_neighbours(vectors, SANITY_WORDS[lang])
            LOGGER.info("sanity neighbours for %s.%s: %s", system, lang, json.dumps(neighbours, ensure_ascii=False))

    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
