"""Hybrid fusion of T3 retrieval runs (X2.4).

Two fusions are provided because they answer different questions:

* **Reciprocal rank fusion (RRF)** combines *ranks*: ``sum_i w_i / (k + rank_i)``.
  It needs no score calibration, so it is safe when the components have wildly
  different score scales (BM25 scores versus cosine similarities).
* **z-scored weighted sum** combines *scores*: each component's scores are
  standardised per query before mixing.  Standardising per query is essential:
  a global standardisation would let a component with a larger score spread
  dominate simply because its numbers are bigger, not because it is better.

A rank is 1-based and ties are broken by the smaller candidate index, matching
:func:`src.retrieval.rank_of_gold`, so fusion never invents a better rank for a
candidate than the components agree on.

All components must be scored against the **same candidate pool in the same
order**; fusing rankings over differently sized pools is meaningless and is
rejected.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

LOGGER = logging.getLogger("fusion")

DEFAULT_RRF_K = 60
SUPPORTED_METHODS = ("rrf", "zscore")


def ranks_of(scores: np.ndarray) -> np.ndarray:
    """Return 1-based ranks per row, ties broken by the smaller column index."""
    if scores.ndim != 2:
        raise ValueError("scores must be a 2-D matrix")
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks


def rrf(scores: Sequence[np.ndarray], *, k: int = DEFAULT_RRF_K, weights: Sequence[float] | None = None) -> np.ndarray:
    """Return the reciprocal-rank-fusion score matrix.

    Args:
        scores: one ``(n_queries, n_candidates)`` matrix per component.
        k: the RRF smoothing constant; larger values flatten the contribution of
            the very top ranks.
        weights: per-component weights, defaulting to equal.
    """
    components = _check_components(scores)
    if k < 1:
        raise ValueError("k must be >= 1")
    weight = _check_weights(weights, len(components))

    fused = np.zeros_like(components[0], dtype=np.float32)
    for matrix, component_weight in zip(components, weight):
        fused += component_weight * (1.0 / (k + ranks_of(matrix)))
    return fused


def zscore_fusion(
    scores: Sequence[np.ndarray], *, weights: Sequence[float] | None = None
) -> np.ndarray:
    """Return the z-scored weighted-sum score matrix.

    Each component is standardised **within each query** (across candidates)
    before weighting, so a component with a naturally wider score range cannot
    dominate through scale alone.
    """
    components = _check_components(scores)
    weight = _check_weights(weights, len(components))

    fused = np.zeros_like(components[0], dtype=np.float32)
    for matrix, component_weight in zip(components, weight):
        mean = matrix.mean(axis=1, keepdims=True)
        std = matrix.std(axis=1, keepdims=True)
        # A component that is constant for a query carries no information about
        # which candidate to prefer; contributing zeros is the honest behaviour.
        standardised = np.divide(
            matrix - mean, std, out=np.zeros_like(matrix), where=std > 0
        )
        fused += component_weight * standardised
    return fused


def fuse(
    scores: Sequence[np.ndarray],
    *,
    method: str = "rrf",
    weights: Sequence[float] | None = None,
    k: int = DEFAULT_RRF_K,
) -> np.ndarray:
    """Dispatch to :func:`rrf` or :func:`zscore_fusion`."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"unknown fusion method {method!r}; expected one of {SUPPORTED_METHODS}")
    if method == "rrf":
        return rrf(scores, k=k, weights=weights)
    return zscore_fusion(scores, weights=weights)


def _check_components(scores: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Validate that every component is a finite matrix of the same shape."""
    if len(scores) < 2:
        raise ValueError("fusion needs at least two components")
    matrices = [np.asarray(matrix, dtype=np.float32) for matrix in scores]
    for matrix in matrices:
        if matrix.ndim != 2 or matrix.size == 0:
            raise ValueError("every component must be a non-empty 2-D matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("every component must be finite")
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        shapes = [matrix.shape for matrix in matrices]
        raise ValueError(
            f"components must share one candidate pool; got shapes {shapes}. "
            "Fusing runs over differently sized pools is not meaningful."
        )
    return matrices


def _check_weights(weights: Sequence[float] | None, count: int) -> np.ndarray:
    """Return validated weights (equal by default)."""
    if weights is None:
        return np.full(count, 1.0 / count, dtype=np.float32)
    values = np.asarray(list(weights), dtype=np.float32)
    if values.shape != (count,):
        raise ValueError(f"{len(values)} weights for {count} components")
    if not np.all(np.isfinite(values)):
        raise ValueError("weights must be finite")
    if np.any(values < 0):
        raise ValueError("weights must be non-negative")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("weights must not sum to zero")
    return values / total


@dataclass(frozen=True)
class FusionComponent:
    """One named score matrix taking part in a fusion.

    ``name`` is used only for logging and for the per-item file's notes; the
    matrix must already be ``(n_queries, n_candidates)`` and row-aligned with the
    evaluation pool.
    """

    name: str
    scores: np.ndarray

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a fusion component needs a name")
        matrix = np.asarray(self.scores, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"{self.name}: scores must be 2-D")
        object.__setattr__(self, "scores", matrix)


def combine(
    components: Sequence[FusionComponent],
    *,
    method: str = "rrf",
    weights: Sequence[float] | None = None,
    k: int = DEFAULT_RRF_K,
) -> np.ndarray:
    """Fuse named components, logging their names for the audit trail."""
    names = [component.name for component in components]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate component names: {names}")
    LOGGER.info("fusing %s with %s", names, method)
    return fuse([component.scores for component in components], method=method, weights=weights, k=k)
