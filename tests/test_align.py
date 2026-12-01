"""Tests for Procrustes alignment (S21), using the synthetic rotated fixture.

The fixture in ``tests/conftest.py`` builds ``target = source @ rotation`` with a
random orthogonal rotation, so the correct mapping for these vectors is exactly
that rotation.
"""

from __future__ import annotations

import numpy as np
import pytest

from types import SimpleNamespace

from src.embeddings.align import (
    apply_mapping,
    clean_dictionary,
    fit_mapping,
    is_orthogonal,
    l2_normalize,
    procrustes,
    procrustes_centred,
    read_pairs,
    refine_mapping,
    seed_accuracy,
)


def _random_orthonormal_rows(rng: np.random.Generator, rows: int, dim: int) -> np.ndarray:
    """Return ``rows`` random rows, unit-normalised (a stand-in for word vectors)."""
    return l2_normalize(rng.normal(size=(rows, dim)))


def _random_rotation(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Return a random orthogonal matrix via the QR of a Gaussian matrix."""
    matrix, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return matrix.astype(np.float32)


def _fake_vectors(rng: np.random.Generator, count: int, dim: int):
    """Return a minimal ``word -> vector`` mapping object for refinement tests."""
    words = [f"w{index:03d}" for index in range(count)]
    matrix = _random_orthonormal_rows(rng, count, dim)
    return _VectorTable({word: matrix[index] for index, word in enumerate(words)})


class _VectorTable:
    """The small slice of the gensim KeyedVectors interface that refinement uses."""

    def __init__(self, table: dict[str, np.ndarray]) -> None:
        self._table = table
        self.vector_size = int(next(iter(table.values())).shape[0])

    @property
    def key_to_index(self) -> dict[str, int]:
        return {word: index for index, word in enumerate(self._table)}

    def __contains__(self, word: object) -> bool:
        return word in self._table

    def __getitem__(self, word: str) -> np.ndarray:
        return self._table[word]

    def __setitem__(self, word: str, value: np.ndarray) -> None:
        self._table[word] = value


def test_procrustes_on_identical_vectors_returns_identity():
    """A mapping fitted against itself must be the identity."""
    rng = np.random.default_rng(0)
    vectors = l2_normalize(rng.normal(size=(12, 8)))
    mapping = procrustes(vectors, vectors)
    assert np.allclose(mapping, np.eye(8), atol=1e-5)


def test_procrustes_recovers_a_known_rotation(synthetic_embeddings):
    """The fitted mapping must recover the rotation that generated the target."""
    source = synthetic_embeddings["source"]
    target = synthetic_embeddings["target"]
    rotation = synthetic_embeddings["rotation"]

    mapping = procrustes(source, target)

    assert np.allclose(mapping, rotation, atol=1e-4)
    assert np.allclose(source @ mapping, target, atol=1e-4)


def test_procrustes_returns_an_orthogonal_matrix(synthetic_embeddings):
    """Orthogonality is the defining constraint of the Procrustes solution."""
    mapping = procrustes(synthetic_embeddings["source"], synthetic_embeddings["target"])

    assert is_orthogonal(mapping)
    assert np.allclose(mapping.T @ mapping, np.eye(mapping.shape[0]), atol=1e-5)
    assert np.isclose(np.linalg.det(mapping), 1.0, atol=1e-4) or np.isclose(
        np.linalg.det(mapping), -1.0, atol=1e-4
    )


def test_apply_mapping_returns_unit_rows(synthetic_embeddings):
    """Mapped vectors are re-normalized, so cosine similarity is well defined."""
    mapping = procrustes(synthetic_embeddings["source"], synthetic_embeddings["target"])
    mapped = apply_mapping(synthetic_embeddings["source"], mapping)

    norms = np.linalg.norm(mapped, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_procrustes_rejects_mismatched_shapes():
    """A shape mismatch must fail loudly rather than align the wrong rows."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="same shape"):
        procrustes(rng.normal(size=(5, 4)), rng.normal(size=(6, 4)))


def test_procrustes_rejects_non_finite_values():
    """NaN input must not silently produce a mapping."""
    matrix = np.eye(4)
    matrix[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        procrustes(matrix, np.eye(4))


class _Vectors(dict):
    """Minimal stand-in for a gensim ``KeyedVectors`` (membership + lookup)."""

    def __getitem__(self, key):
        return super().__getitem__(key)


def test_fit_mapping_drops_out_of_vocabulary_pairs(synthetic_embeddings):
    """Pairs missing from either vocabulary are skipped and counted."""
    source = synthetic_embeddings["source"]
    target = synthetic_embeddings["target"]
    words = [f"w{index}" for index in range(len(source))]

    source_vectors = _Vectors({word: source[index] for index, word in enumerate(words)})
    target_vectors = _Vectors({word: target[index] for index, word in enumerate(words)})
    pairs = [(word, word) for word in words]
    pairs += [("missing_hi", words[0]), (words[0], "missing_en")]

    mapping, n_used = fit_mapping(source_vectors, target_vectors, pairs)

    assert n_used == len(words)
    assert np.allclose(mapping, synthetic_embeddings["rotation"], atol=1e-4)


def test_fit_mapping_requires_enough_pairs():
    """One surviving pair cannot determine an orthogonal mapping."""
    vectors = _Vectors({"a": np.ones(4, dtype=np.float32)})
    with pytest.raises(ValueError, match="cannot fit"):
        fit_mapping(vectors, vectors, [("a", "a"), ("b", "b")])


def test_read_pairs_parses_tab_separated_dictionary(tmp_path):
    """MUSE dictionaries are two tab-separated fields per line."""
    path = tmp_path / "hi-en.txt"
    path.write_text("के\tof\n\nमें\tin\n", encoding="utf-8")

    assert read_pairs(path) == [("के", "of"), ("में", "in")]


def test_read_pairs_rejects_malformed_lines(tmp_path):
    """A line without exactly two fields must fail with its location."""
    path = tmp_path / "bad.txt"
    path.write_text("के\tमें\tका\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected two tab-separated fields"):
        read_pairs(path)


def test_seed_accuracy_is_high_after_mapping(synthetic_embeddings):
    """Seed accuracy is near 1.0 once the mapping is fitted; a direction bug shows up as low."""
    source = synthetic_embeddings["source"]
    target = synthetic_embeddings["target"]
    words = [f"w{index}" for index in range(len(source))]
    source_vectors = _Vectors({word: source[index] for index, word in enumerate(words)})
    target_vectors = _Vectors({word: target[index] for index, word in enumerate(words)})
    pairs = [(word, word) for word in words]

    mapping, _ = fit_mapping(source_vectors, target_vectors, pairs)
    accuracy = seed_accuracy(source_vectors, target_vectors, pairs, mapping, top_k=1)

    assert accuracy >= 0.95


def test_seed_accuracy_is_low_with_the_wrong_direction(synthetic_embeddings):
    """Applying ``W^T`` instead of ``W`` must not look like a good mapping."""
    source = synthetic_embeddings["source"]
    target = synthetic_embeddings["target"]
    words = [f"w{index}" for index in range(len(source))]
    source_vectors = _Vectors({word: source[index] for index, word in enumerate(words)})
    target_vectors = _Vectors({word: target[index] for index, word in enumerate(words)})
    pairs = [(word, word) for word in words]

    mapping, _ = fit_mapping(source_vectors, target_vectors, pairs)
    accuracy = seed_accuracy(source_vectors, target_vectors, pairs, mapping.T, top_k=1)

    assert accuracy < 0.5


# --- X3.3: dictionary cleaning, centring and refinement ------------------------


def test_one_to_one_cleaning_drops_shared_sources_and_targets():
    pairs = [("a", "x"), ("a", "y"), ("b", "y"), ("c", "z"), ("d", "w")]
    # "a" has two targets and "y" has two sources, so only (c, z) and (d, w) survive.
    assert clean_dictionary(pairs, strategy="one_to_one") == [("c", "z"), ("d", "w")]


def test_drop_shared_target_keeps_targets_shared_by_several_sources():
    pairs = [("a", "x"), ("a", "y"), ("b", "y"), ("c", "z")]
    # "a" is dropped for having two targets; "y" being shared by b does not matter.
    assert clean_dictionary(pairs, strategy="drop_shared_target") == [("b", "y"), ("c", "z")]


def test_cleaning_can_be_disabled():
    pairs = [("a", "x"), ("a", "y")]
    assert clean_dictionary(pairs, strategy="none") == pairs


def test_cleaning_preserves_input_order():
    pairs = [("c", "z"), ("a", "x"), ("b", "y")]
    assert clean_dictionary(pairs, strategy="one_to_one") == pairs


def test_cleaning_rejects_an_unknown_strategy():
    with pytest.raises(ValueError, match="unknown strategy"):
        clean_dictionary([("a", "x")], strategy="magic")


def test_cleaning_fails_loudly_if_it_leaves_too_few_pairs():
    with pytest.raises(ValueError, match="cannot fit an orthogonal mapping"):
        clean_dictionary([("a", "x"), ("a", "y")], strategy="one_to_one")


def test_centred_procrustes_is_orthogonal_and_recovers_a_rotation():
    rng = np.random.default_rng(0)
    source = _random_orthonormal_rows(rng, 400, 8)
    rotation = _random_rotation(rng, 8)
    target = source @ rotation
    mapping = procrustes_centred(source, target)
    assert is_orthogonal(mapping)
    # A pure rotation with no offset should still be recovered after centring.
    np.testing.assert_allclose(apply_mapping(source, mapping), target, atol=1e-4)


def test_centred_procrustes_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        procrustes_centred(np.zeros((4, 3), dtype=np.float32), np.zeros((5, 3), dtype=np.float32))


def test_refinement_with_zero_iterations_returns_the_input_mapping():
    rng = np.random.default_rng(1)
    mapping = _random_rotation(rng, 6)
    source = _fake_vectors(rng, 20, 6)
    target = _fake_vectors(rng, 20, 6)
    returned, history = refine_mapping(
        source,
        target,
        [],
        mapping,
        source_candidates=list(source.key_to_index),
        target_candidates=list(target.key_to_index),
        iterations=0,
    )
    assert history == []
    np.testing.assert_allclose(returned, mapping)


def test_refinement_improves_or_holds_a_recoverable_rotation():
    """Refinement must not destroy a mapping it is given a perfect seed for."""
    rng = np.random.default_rng(2)
    rotation = _random_rotation(rng, 8)
    source = _fake_vectors(rng, 60, 8)
    # Build a target vocabulary that is exactly the rotated source vocabulary.
    target = _fake_vectors(rng, 60, 8)
    for word, index in list(target.key_to_index.items()):
        target[word] = apply_mapping(source[word][None, :], rotation)[0]

    before = procrustes(
        np.vstack([source[word] for word in source.key_to_index]),
        np.vstack([target[word] for word in target.key_to_index]),
    )
    refined, history = refine_mapping(
        source,
        target,
        [],
        before,
        source_candidates=list(source.key_to_index),
        target_candidates=list(target.key_to_index),
        iterations=2,
    )
    assert len(history) == 2
    assert is_orthogonal(refined)
    # The induced dictionary should be large: the spaces are exactly related.
    assert history[-1] > 30


def test_refinement_streams_the_grid_instead_of_materialising_it():
    """The mutual-NN grid must be chunked (X3.3 OOM'd at 41 GiB without this)."""
    import inspect

    source = inspect.getsource(refine_mapping)
    assert "chunk" in source
    assert "@ target_matrix.T" in source


def test_rcsls_hinge_is_large_for_a_bad_pair_and_zero_for_a_good_one():
    """The surrogate must penalise a wrong pair and ignore a correct one.

    The first version of ``rcsls`` had this backwards (``+2*gold - worst_target
    - worst_source``), which made the loss *largest* on correct pairs and drove
    a perfect map to top-1 0.002.  These are the two controlled cases that
    exposed it.
    """
    from src.embeddings.align import _rcsls_block

    dim = 4
    # Two source words, two target words, cosine similarities chosen by hand.
    source = np.eye(dim, dtype=np.float32)
    target = np.eye(dim, dtype=np.float32)
    rows = np.array([0], dtype=np.int64)
    golds = np.array([0], dtype=np.int64)

    # Perfect pair: x0 aligns with y0, and both decoys are orthogonal.
    identity = np.eye(dim, dtype=np.float32)
    loss_good, _ = _rcsls_block(source, target, identity, np.ones(dim, np.float32), rows, golds, 0.0)
    assert loss_good == pytest.approx(0.0, abs=1e-6)

    # Swap the decoy so the "gold" target is the worst possible match.
    bad_target = target[[1, 0], :]
    loss_bad, _ = _rcsls_block(source, bad_target, identity, np.ones(dim, np.float32), rows, golds, 0.0)
    assert loss_bad > loss_good


def test_rcsls_gradient_matches_finite_differences():
    """The analytic gradient must match a central-difference approximation."""
    from src.embeddings.align import _rcsls_block

    rng = np.random.default_rng(7)
    dim, vocab, n_pairs = 6, 25, 8
    source = l2_normalize(rng.normal(size=(vocab, dim))).astype(np.float64)
    target = l2_normalize(rng.normal(size=(vocab, dim))).astype(np.float64)
    rows = rng.choice(vocab, n_pairs, replace=False).astype(np.int64)
    golds = ((rows + 4) % vocab).astype(np.int64)
    mapping = np.linalg.qr(rng.normal(size=(dim, dim)))[0]

    def loss_of(matrix: np.ndarray) -> float:
        mapped = source @ matrix
        norms = np.maximum(np.linalg.norm(mapped, axis=1), 1e-12)
        unit = mapped / norms[:, None]
        return _rcsls_block(
            source,
            target,
            unit,
            norms,
            rows,
            golds,
            0.0,
        )[0]

    mapped = source @ mapping
    norms = np.linalg.norm(mapped, axis=1)
    _, analytic = _rcsls_block(
        source,
        target,
        mapped / norms[:, None],
        norms,
        rows,
        golds,
        0.0,
    )

    step = 1e-6
    numeric = np.zeros((dim, dim))
    for i in range(dim):
        for j in range(dim):
            plus = mapping.copy()
            plus[i, j] += step
            minus = mapping.copy()
            minus[i, j] -= step
            numeric[i, j] = (loss_of(plus) - loss_of(minus)) / (2 * step)

    assert np.abs(analytic - numeric).max() < 1e-4


def test_rcsls_leaves_a_perfect_map_untouched():
    """With margin 0 a map that already ranks every seed pair first cannot move."""
    rng = np.random.default_rng(11)
    dim, vocab = 12, 200
    source = _fake_vectors(rng, vocab, dim)
    rotation = _random_rotation(rng, dim)
    target = _fake_vectors(rng, vocab, dim)
    for word in list(target.key_to_index):
        target[word] = apply_mapping(source[word][None, :], rotation)[0]
    pairs = [(f"w{index:03d}", f"w{index:03d}") for index in range(0, vocab, 2)]

    mapping = procrustes(
        np.vstack([source[a] for a, _ in pairs]),
        np.vstack([target[b] for _, b in pairs]),
    )
    before = seed_accuracy(source, target, pairs, mapping)
    assert before == pytest.approx(1.0)

    from src.embeddings.align import rcsls

    refined, history = rcsls(
        source,
        target,
        pairs,
        mapping,
        source_candidates=list(source.key_to_index),
        target_candidates=list(target.key_to_index),
        iterations=3,
    )
    assert history == [0.0]
    assert seed_accuracy(source, target, pairs, refined) == pytest.approx(before)
    assert is_orthogonal(refined)


def test_rcsls_improves_a_random_rotation():
    """From a useless map the surrogate must move in the right direction."""
    rng = np.random.default_rng(3)
    dim, vocab = 16, 240
    source = _fake_vectors(rng, vocab, dim)
    rotation = _random_rotation(rng, dim)
    target = _fake_vectors(rng, vocab, dim)
    for word in list(target.key_to_index):
        target[word] = apply_mapping(source[word][None, :], rotation)[0]
    pairs = [(f"w{index:03d}", f"w{index:03d}") for index in range(0, vocab, 2)]

    from src.embeddings.align import rcsls

    start = _random_rotation(rng, dim)
    before = seed_accuracy(source, target, pairs, start)
    refined, history = rcsls(
        source,
        target,
        pairs,
        start,
        source_candidates=list(source.key_to_index),
        target_candidates=list(target.key_to_index),
        iterations=40,
        learning_rate=0.3,
    )
    assert history[-1] < history[0]
    assert seed_accuracy(source, target, pairs, refined) > before
    assert is_orthogonal(refined)


def test_rcsls_is_deterministic_for_a_fixed_seed():
    """Batching samples pairs, so the seed must fully determine the result."""
    rng = np.random.default_rng(5)
    dim, vocab = 8, 120
    source = _fake_vectors(rng, vocab, dim)
    target = _fake_vectors(rng, vocab, dim)
    pairs = [(f"w{index:03d}", f"w{index:03d}") for index in range(0, vocab, 2)]
    mapping = _random_rotation(rng, dim)

    from src.embeddings.align import rcsls

    first, _ = rcsls(
        source,
        target,
        pairs,
        mapping,
        source_candidates=list(source.key_to_index),
        target_candidates=list(target.key_to_index),
        iterations=3,
        batch_size=16,
        seed=123,
    )
    second, _ = rcsls(
        source,
        target,
        pairs,
        mapping,
        source_candidates=list(source.key_to_index),
        target_candidates=list(target.key_to_index),
        iterations=3,
        batch_size=16,
        seed=123,
    )
    np.testing.assert_allclose(first, second)
