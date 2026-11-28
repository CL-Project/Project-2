"""Tests for the second-phase CLI plumbing (X0.4).

Three properties matter and each is easy to break silently:

1. ``--tag`` changes the *logged* system id and therefore the per-item filename,
   but not the system whose vectors are loaded.
2. ``--static-root`` pointing away from the frozen directory namespaces the
   derived caches (CSLS ``r_S``, SIF principal components).  Two roots that share
   a basename must not collide — the first version keyed the cache by the
   directory's basename only, so a temporary root called ``static`` reused the
   frozen model's cached terms.
3. The frozen root keeps the original, un-prefixed cache names, so the frozen
   rows stay reproducible.
"""

from pathlib import Path

import pytest

from scripts.run_eval import (
    _cache_system,
    _note_string,
    parse_args,
    report_system,
    static_cache_slug,
)
from src.embeddings import static


def make_args(*extra: str):
    return parse_args(["--task", "t1_bli", "--system", "w2v", *extra])


def test_report_system_without_tag_is_the_plain_system():
    assert report_system(make_args()) == "w2v"


def test_tag_is_appended_to_the_logged_system():
    assert report_system(make_args("--tag", "t1")) == "w2v-t1"


def test_note_string_carries_tag_track_and_root():
    args = make_args("--tag", "t1", "--track", "tuned", "--static-root", "/tmp/some-root")
    note = _note_string(args, {"mapping_pairs": 7})
    assert "mapping_pairs=7" in note
    assert "tag=t1" in note
    assert "track=tuned" in note
    assert "static_root=/tmp/some-root" in note


def test_frozen_root_keeps_the_original_cache_names():
    args = make_args()
    assert static_cache_slug(args) == ""
    assert _cache_system(args, "w2v") == "w2v"


def test_custom_root_namespaces_the_caches():
    args = make_args("--static-root", "/tmp/run-17/static")
    slug = static_cache_slug(args)
    assert slug.startswith("static-")
    assert _cache_system(args, "w2v") == f"{slug}__w2v"
    assert _cache_system(args, "w2v") != "w2v"


def test_two_roots_with_the_same_basename_do_not_collide():
    """Regression: ``runA/static`` and ``runB/static`` used to share one cache."""
    first = static_cache_slug(make_args("--static-root", "/tmp/runA/static"))
    second = static_cache_slug(make_args("--static-root", "/tmp/runB/static"))
    assert first != second


def test_frozen_root_spelled_out_explicitly_is_treated_as_frozen():
    args = make_args("--static-root", str(static.STATIC_ROOT))
    assert static_cache_slug(args) == ""


def test_train_static_refuses_to_overwrite_the_frozen_root(tmp_path):
    """``train_static.py --static-root data/vectors/static`` must stop, not overwrite."""
    from scripts.train_static import main

    with pytest.raises(SystemExit):
        main(["--system", "w2v", "--lang", "hi", "--static-root", str(static.STATIC_ROOT)])
