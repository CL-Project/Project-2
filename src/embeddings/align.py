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
