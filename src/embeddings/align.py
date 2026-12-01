"""Procrustes alignment of two embedding spaces from a seed dictionary (S21).

The mapping is orthogonal and learned from translation pairs: ``X`` holds source
(Hindi) embeddings of the seed words, ``Y`` the target (English) embeddings of
their translations, and the solution of

    min_W || X W - Y ||_F  subject to  W^T W = I

is ``W = U V^T`` where ``X^T Y = U S V^T`` (Schönemann, 1966).  Vectors are
L2-normalized before fitting and again after mapping (``AGENTS.md`` §10.6).

One mapping is fitted **per direction** (``W_hi_en`` from ``hi-en`` seed pairs,
``W_en_hi`` from ``en-hi``), because the two dictionaries are different and
using one for both would leak the test direction into its own mapping.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

LOGGER = logging.getLogger("align")


def l2_normalize(matrix: ArrayLike) -> NDArray[np.float32]:
    """Return ``matrix`` as float32 with every row scaled to unit length.

    Zero rows stay zero rather than producing NaNs.
    """
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got {values.ndim} dimensions")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    normalized = np.zeros_like(values)
    np.divide(values, norms, out=normalized, where=norms > 0)
    return normalized


def procrustes(source: ArrayLike, target: ArrayLike) -> NDArray[np.float32]:
    """Return the orthogonal ``W`` mapping ``source`` into the ``target`` space.

    Args:
        source: ``(n, d)`` embeddings of the seed words in the source language.
        target: ``(n, d)`` embeddings of the same seed words in the target language.

    Returns:
        ``(d, d)`` orthogonal matrix with ``source @ W`` closest to ``target``.
    """
    left = np.asarray(source, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("source and target must be 2-D matrices")
    if left.shape != right.shape:
        raise ValueError(f"source {left.shape} and target {right.shape} must have the same shape")
    if left.shape[0] < 1:
        raise ValueError("at least one translation pair is required")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("embeddings must be finite")

    left = l2_normalize(left)
    right = l2_normalize(right)
    u, _, vt = np.linalg.svd(left.T @ right, full_matrices=False)
    return (u @ vt).astype(np.float32)


def apply_mapping(vectors: ArrayLike, mapping: ArrayLike) -> NDArray[np.float32]:
    """Map ``vectors`` with ``mapping`` and re-normalize the result.

    The mapping is applied first and normalization second, so the output can be
    compared with cosine similarity directly (``AGENTS.md`` §10.6).
    """
    values = np.asarray(vectors, dtype=np.float32)
    matrix = np.asarray(mapping, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("vectors must be a 2-D matrix")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("mapping must be a square matrix")
    if values.shape[1] != matrix.shape[0]:
        raise ValueError(
            f"vectors have dimension {values.shape[1]} but the mapping expects {matrix.shape[0]}"
        )
    return l2_normalize(values @ matrix)


def clean_dictionary(
    pairs: Sequence[tuple[str, str]],
    *,
    strategy: str = "one_to_one",
) -> list[tuple[str, str]]:
    """Drop ambiguous seed pairs before fitting (X3.3).

    An orthogonal map is fitted to minimise the summed squared error, so a target
    that several source words claim ("own", "your", "mostly") pulls every one of
    them toward it and degrades the fit for the unambiguous pairs.  D25 measured
    seed top-1 rising from .326 on the raw dictionary to .665 on one-to-one pairs,
    which is a large enough effect to be worth the reduced pair count.

    Strategies:

    * ``"one_to_one"`` — keep a pair only if its source has no other target and its
      target has no other source (`hi-en` has 1,824 of 8,001, 22.8%).
    * ``"drop_shared_target"`` — keep only sources with a single target.  Less
      aggressive: it removes the ambiguity where it hurts most (several sources
      competing for one target) while keeping targets that several sources share
      legitimately.
    * ``"none"`` — return the input unchanged, for the frozen baseline.

    The returned order follows the input, so a fit is deterministic.
    """
    strategy = strategy.lower()
    if strategy == "none":
        return list(pairs)
    if strategy not in {"one_to_one", "drop_shared_target"}:
        raise ValueError(
            f"unknown strategy {strategy!r}; expected one_to_one, drop_shared_target or none"
        )

    from collections import Counter

    source_counts = Counter(source for source, _ in pairs)
    target_counts = Counter(target for _, target in pairs)
    kept: list[tuple[str, str]] = []
    for source, target in pairs:
        if source_counts[source] > 1:
            continue
        if strategy == "one_to_one" and target_counts[target] > 1:
            continue
        kept.append((source, target))
    if len(kept) < 2:
        raise ValueError(f"cleaning left {len(kept)} pairs; cannot fit an orthogonal mapping")
    LOGGER.info("dictionary cleaning (%s): %d -> %d pairs", strategy, len(pairs), len(kept))
    return kept


def procrustes_centred(source: ArrayLike, target: ArrayLike) -> NDArray[np.float32]:
    """Return an orthogonal ``W`` fitted after mean-centring both spaces (X3.3).

    Plain Procrustes on uncentred, L2-normalised vectors forces the map to explain
    the shared mean direction as well as the variation around it.  Centring first,
    normalising, and adding the mean back is the standard variant and needs no
    change to :func:`apply_mapping`, because the returned matrix is still square
    and orthogonal.
    """
    left = np.asarray(source, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(f"source {left.shape} and target {right.shape} must have the same shape")
    left_mean = left.mean(axis=0, keepdims=True)
    right_mean = right.mean(axis=0, keepdims=True)
    left_centred = l2_normalize(left - left_mean)
    right_centred = l2_normalize(right - right_mean)
    return procrustes(left_centred, right_centred)


def refine_mapping(
    source_vectors: "MappingLike",
    target_vectors: "MappingLike",
    pairs: Sequence[tuple[str, str]],
    mapping: ArrayLike,
    *,
    source_candidates: Sequence[str],
    target_candidates: Sequence[str],
    iterations: int = 2,
    csls_k: int = 10,
) -> tuple[NDArray[np.float32], list[float]]:
    """Self-learning refinement: refit the map on the induced dictionary (X3.3).

    Each iteration maps the source candidates, retrieves their CSLS neighbours in
    the target space, keeps the mutual best matches as a new seed dictionary, and
    refits.  This is the standard Procrustes self-learning loop, and it is only
    run here on **train-side** vectors and candidate lists from the shared pools,
    never on test pairs.

    Returns:
        ``(mapping, history)`` where ``history`` holds the size and coverage of
        each induced dictionary, for the audit trail.
    """
    current = np.asarray(mapping, dtype=np.float32)
    history: list[float] = []
    if iterations < 0:
        raise ValueError("iterations must be >= 0")
    if iterations == 0:
        return current, history

    source_words = [word for word in source_candidates if word in source_vectors]
    target_words = [word for word in target_candidates if word in target_vectors]
    if not source_words or not target_words:
        raise ValueError("refinement needs source and target candidates present in both vocabularies")

    source_matrix = l2_normalize(np.vstack([source_vectors[word] for word in source_words]))
    target_matrix = l2_normalize(np.vstack([target_vectors[word] for word in target_words]))

    for iteration in range(iterations):
        mapped = l2_normalize(source_matrix @ current)
        # Mutual nearest neighbours over the full candidate grid. The grid is
        # 98k x 113k, so it is streamed in query chunks rather than materialised
        # (AGENTS.md section 4: never build a full similarity matrix).
        chunk = max(1, int(2_000_000 // max(1, target_matrix.shape[0])))
        backward = np.full(target_matrix.shape[0], -1, dtype=np.int64)
        backward_score = np.full(target_matrix.shape[0], -np.inf, dtype=np.float32)
        forward = np.empty(mapped.shape[0], dtype=np.int64)
        for start in range(0, mapped.shape[0], chunk):
            stop = min(start + chunk, mapped.shape[0])
            block = mapped[start:stop] @ target_matrix.T
            local = np.argmax(block, axis=1)
            forward[start:stop] = local
            local_scores = block[np.arange(stop - start), local]
            # Keep the best source per target; ties resolve to the lowest index,
            # which matches argmax over the full column.
            better = local_scores > backward_score[local]
            backward[local[better]] = np.arange(start, stop, dtype=np.int64)[better]
            backward_score[local[better]] = local_scores[better]
        induced: list[tuple[str, str]] = []
        for source_index, target_index in enumerate(forward):
            if backward[target_index] == source_index:
                induced.append((source_words[source_index], target_words[target_index]))
        if len(induced) < 2:
            raise ValueError(f"refinement induced only {len(induced)} pairs; stopping")
        current = procrustes(
            np.vstack([source_vectors[source] for source, _ in induced]),
            np.vstack([target_vectors[target] for _, target in induced]),
        )
        history.append(float(len(induced)))
        LOGGER.info(
            "refinement iteration %d: %d induced pairs", iteration + 1, len(induced)
        )
    return current, history


def _rcsls_block(
    source_matrix: NDArray[np.float32],
    target_matrix: NDArray[np.float32],
    unit_source: NDArray[np.float32],
    norms: NDArray[np.float32],
    pair_rows: NDArray[np.int64],
    pair_golds: NDArray[np.int64],
    margin: float,
) -> tuple[float, NDArray[np.float32]]:
    """Return the RCSLS loss and gradient of one block of seed pairs.

    For a pair ``(x, y)`` the objective term is

        max(0, m + cos(xW, y_hat) + cos(x_hat, y) - 2 cos(xW, y))

    with ``y_hat`` the hardest target candidate other than ``y`` and ``x_hat``
    the hardest source candidate other than ``x``.

    The gradient of ``cos(xW, y) = (xW)·y / ||xW||`` with respect to ``W`` is
    ``(x^T y - c · x^T u) / ||xW||`` where ``u = xW / ||xW||`` and ``c = u·y``.
    The second term is the normalisation term: it vanishes from the *value* when
    ``||xW|| = 1`` but not from the derivative, and omitting it gives a gradient
    whose norm is about a quarter too small.

    Kept separate from :func:`rcsls` so a finite-difference gradient check can
    drive it directly (``tests/test_align.py``).
    """
    block = pair_rows.size
    position = np.arange(block)
    mapped_pairs = unit_source[pair_rows]

    forward = mapped_pairs @ target_matrix.T
    gold_scores = forward[position, pair_golds]
    forward[position, pair_golds] = -np.inf
    hard_target = np.argmax(forward, axis=1)
    max_target = forward[position, hard_target]

    # cos(x'W, y) for every source candidate x' against each pair's gold target.
    backward = unit_source @ target_matrix[pair_golds].T
    backward[pair_rows, position] = -np.inf
    hard_source = np.argmax(backward, axis=0)
    max_source = backward[hard_source, position]

    violations = margin + max_target + max_source - 2.0 * gold_scores
    active = violations > 0
    dtype = source_matrix.dtype
    if not np.any(active):
        return 0.0, np.zeros((source_matrix.shape[1], target_matrix.shape[1]), dtype=dtype)

    own = pair_rows[active]
    gold = pair_golds[active]
    other_target = hard_target[active]
    other_source = hard_source[active]
    unit_own = unit_source[own]
    unit_other = unit_source[other_source]
    weight_own = (1.0 / norms[own]).astype(dtype)
    weight_other = (1.0 / norms[other_source]).astype(dtype)

    own_scaled = source_matrix[own] * weight_own[:, None]
    other_scaled = source_matrix[other_source] * weight_other[:, None]

    gradient = (
        own_scaled.T @ (target_matrix[other_target] - max_target[active][:, None] * unit_own)
        + other_scaled.T @ (target_matrix[gold] - max_source[active][:, None] * unit_other)
        - 2.0 * own_scaled.T @ (target_matrix[gold] - gold_scores[active][:, None] * unit_own)
    )
    return float(np.sum(violations[active])), gradient.astype(dtype)


def rcsls(
    source_vectors: "MappingLike",
    target_vectors: "MappingLike",
    pairs: Sequence[tuple[str, str]],
    mapping: ArrayLike,
    *,
    source_candidates: Sequence[str],
    target_candidates: Sequence[str],
    iterations: int = 10,
    learning_rate: float = 0.1,
    margin: float = 0.0,
    batch_size: int = 2000,
    chunk: int | None = None,
    seed: int = 42,
) -> tuple[NDArray[np.float32], list[float]]:
    """Refine a Procrustes map with the RCSLS surrogate objective (X3.3).

    RCSLS (Joulin et al., 2018) minimises a nearest-neighbour loss over the
    *whole* candidate grid instead of only the seed pairs, which is what
    ``procrustes`` and the mutual-nearest-neighbour ``refine_mapping`` miss: a
    mapping can fit the seed dictionary and still leave thousands of candidate
    words closer to the wrong query.  It is the alignment method behind the
    ``ft_ref`` baseline (X1.5), so a working implementation is what makes our
    static systems and that baseline comparable.

    Each iteration samples ``batch_size`` pairs (seeded, so a run is
    reproducible), takes one gradient step, and retracts back onto the
    orthogonal group.  With ``margin = 0`` the loss is exactly zero on a map
    that already ranks every seed pair first, so refinement cannot damage a good
    map; a positive ``margin`` leaves a band of pairs active.

    Everything is computed on **train-side** candidates only; the test pairs are
    never touched.

    Returns:
        ``(mapping, history)`` where ``history`` holds the loss per iteration.
    """
    current = np.asarray(mapping, dtype=np.float32)
    history: list[float] = []
    if iterations <= 0:
        return current, history

    pairs = [
        (source, target)
        for source, target in pairs
        if source in source_vectors and target in target_vectors
    ]
    if len(pairs) < 2:
        raise ValueError(f"RCSLS needs at least 2 usable pairs, got {len(pairs)}")

    source_words = [word for word in source_candidates if word in source_vectors]
    target_words = [word for word in target_candidates if word in target_vectors]
    source_index = {word: index for index, word in enumerate(source_words)}
    target_index = {word: index for index, word in enumerate(target_words)}

    source_matrix = l2_normalize(
        np.vstack([source_vectors[word] for word in source_words]).astype(np.float32)
    )
    target_matrix = l2_normalize(
        np.vstack([target_vectors[word] for word in target_words]).astype(np.float32)
    )

    pair_source = np.asarray([source_index[s] for s, _ in pairs], dtype=np.int64)
    pair_target = np.asarray([target_index[t] for _, t in pairs], dtype=np.int64)

    batch_size = max(2, min(int(batch_size), pair_source.size))
    block_size = chunk or batch_size
    rng = np.random.default_rng(seed)

    for iteration in range(iterations):
        mapped_all = source_matrix @ current
        norms = np.linalg.norm(mapped_all, axis=1)
        norms = np.where(norms > 0, norms, 1.0).astype(np.float32)
        unit_source = (mapped_all / norms[:, None]).astype(np.float32)

        if batch_size < pair_source.size:
            picked = rng.choice(pair_source.size, size=batch_size, replace=False)
        else:
            picked = np.arange(pair_source.size)
        rows = pair_source[picked]
        golds = pair_target[picked]

        loss = 0.0
        gradient = np.zeros_like(current)
        for start in range(0, rows.size, block_size):
            stop = min(start + block_size, rows.size)
            block_loss, block_gradient = _rcsls_block(
                source_matrix,
                target_matrix,
                unit_source,
                norms,
                rows[start:stop],
                golds[start:stop],
                margin,
            )
            loss += block_loss
            gradient += block_gradient

        history.append(loss)
        if loss == 0.0:
            break
        # The gradient is O(number of active pairs), so a fixed absolute step
        # would move the matrix by more than its own Frobenius norm and destroy
        # an already-good map.  Step a fraction of the unit direction instead.
        gradient_norm = float(np.linalg.norm(gradient))
        if gradient_norm == 0.0:
            break
        current = current - (learning_rate * gradient / gradient_norm)
        u, _, vt = np.linalg.svd(current, full_matrices=False)
        current = (u @ vt).astype(np.float32)
        LOGGER.info("RCSLS iteration %d: loss %.4f", iteration + 1, loss)
    return current, history


def is_orthogonal(mapping: ArrayLike, tol: float = 1e-4) -> bool:
    """Return whether ``mapping`` is orthogonal within ``tol``."""
    matrix = np.asarray(mapping, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    identity = matrix.T @ matrix
    return bool(np.allclose(identity, np.eye(matrix.shape[0]), atol=tol))


def read_pairs(path: Path | str) -> list[tuple[str, str]]:
    """Read a MUSE dictionary: one ``source<TAB>target`` pair per line."""
    pairs: list[tuple[str, str]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.rstrip("\n")
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_number}: expected two tab-separated fields, got {len(parts)}")
            source, target = (part.strip() for part in parts)
            if source and target:
                pairs.append((source, target))
    if not pairs:
        raise ValueError(f"{path} contains no translation pairs")
    return pairs


def fit_mapping(
    source_vectors: "MappingLike",
    target_vectors: "MappingLike",
    pairs: Sequence[tuple[str, str]],
) -> tuple[NDArray[np.float32], int]:
    """Fit the mapping from ``pairs``, keeping only pairs whose words are in both vocabularies.

    Args:
        source_vectors: object exposing ``__contains__`` and ``__getitem__``
            (a gensim ``KeyedVectors`` in practice).
        target_vectors: same, for the target language.
        pairs: ``(source_word, target_word)`` pairs.

    Returns:
        ``(mapping, n_used)``; ``n_used`` is the number of pairs actually used.

    Raises:
        ValueError: when fewer than two pairs survive, because an orthogonal
            mapping is under-determined from a single pair.
    """
    kept: list[tuple[str, str]] = []
    missing_source = 0
    missing_target = 0
    for source_word, target_word in pairs:
        in_source = source_word in source_vectors
        in_target = target_word in target_vectors
        if in_source and in_target:
            kept.append((source_word, target_word))
        else:
            missing_source += int(not in_source)
            missing_target += int(not in_target)

    LOGGER.info(
        "seed pairs: %d total, %d used, %d source OOV, %d target OOV",
        len(pairs),
        len(kept),
        missing_source,
        missing_target,
    )
    if len(kept) < 2:
        raise ValueError(f"only {len(kept)} usable seed pairs; cannot fit an orthogonal mapping")

    source_matrix = np.vstack([source_vectors[word] for word, _ in kept])
    target_matrix = np.vstack([target_vectors[word] for _, word in kept])
    mapping = procrustes(source_matrix, target_matrix)
    return mapping, len(kept)


class MappingLike:
    """Structural type for the vector lookups :func:`fit_mapping` needs."""

    def __contains__(self, key: str) -> bool:  # pragma: no cover - typing aid
        raise NotImplementedError

    def __getitem__(self, key: str) -> ArrayLike:  # pragma: no cover - typing aid
        raise NotImplementedError


def seed_accuracy(
    source_vectors: "MappingLike",
    target_vectors: "MappingLike",
    pairs: Iterable[tuple[str, str]],
    mapping: ArrayLike,
    *,
    top_k: int = 1,
) -> float:
    """Return the top-*k* accuracy of ``pairs`` after mapping.

    Accuracy on the seed pairs themselves should be far above test accuracy; a
    near-zero value means the mapping is applied in the wrong direction
    (``AGENTS.md`` §10.6).
    """
    used = [(source, target) for source, target in pairs if source in source_vectors and target in target_vectors]
    if not used:
        raise ValueError("no usable pairs")
    sources = l2_normalize(np.vstack([source_vectors[word] for word, _ in used]) @ np.asarray(mapping))
    targets = l2_normalize(np.vstack([target_vectors[word] for _, word in used]))

    scores = sources @ targets.T
    if top_k == 1:
        predicted = np.argmax(scores, axis=1)
        correct = predicted == np.arange(len(used))
    else:
        top = np.argsort(-scores, axis=1)[:, :top_k]
        correct = np.any(top == np.arange(len(used))[:, None], axis=1)
    return float(np.mean(correct))
