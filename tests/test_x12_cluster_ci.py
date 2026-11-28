"""Tests for the X1.2 cluster-interval backfill.

The script must (a) never change a point estimate, (b) cluster T3 by gold
paragraph, and (c) leave T3b effectively unclustered because its gold passages
are almost always unique.
"""

import numpy as np
import pandas as pd
import pytest


def make_per_item(ranks, gold_ids):
    return pd.DataFrame(
        {
            "query_id": [f"q{index}" for index in range(len(ranks))],
            "gold_ids": gold_ids,
            "rank_of_best_gold": ranks,
            "top1": [rank <= 1 for rank in ranks],
            "top5": [rank <= 5 for rank in ranks],
            "rr": [1.0 / rank for rank in ranks],
            "n_candidates": [100] * len(ranks),
        }
    )


def test_scores_match_the_reported_metrics():
    from analysis.x12_cluster_ci import score

    frame = make_per_item([1, 2, 6], ['["a"]'] * 3)
    values = score(frame, "t3_xquad")
    assert values["Recall@1"].mean() == pytest.approx(1 / 3)
    assert values["Recall@5"].mean() == pytest.approx(2 / 3)
    assert values["MRR"].mean() == pytest.approx((1 + 0.5 + 1 / 6) / 3)


def test_t3b_scores_use_the_capped_reciprocal_rank():
    from analysis.x12_cluster_ci import score

    frame = make_per_item([1, 20], ['["a"]', '["b"]'])
    values = score(frame, "t3b_miracl")
    assert values["MRR@10"].mean() == pytest.approx(0.5)  # 20 is beyond the cutoff
    assert values["Recall@10"].mean() == pytest.approx(0.5)


def test_shared_gold_paragraphs_share_a_cluster():
    from src.results_log import gold_clusters

    frame = make_per_item([3, 4, 9], ['["xq-001"]', '["xq-001"]', '["xq-002"]'])
    clusters = gold_clusters(frame)
    assert clusters.tolist() == ["xq-001", "xq-001", "xq-002"]


def test_clusters_accept_dict_rows():
    """``read_csv`` yields strings; a caller may pass already-parsed lists."""
    from src.results_log import gold_clusters

    frame = make_per_item([1], [["xq-007"]])
    assert gold_clusters(frame).tolist() == ["xq-007"]


def test_clustering_never_changes_the_point_estimate():
    """The backfill must reproduce ``value`` exactly, clustered or not."""
    from src.metrics import bootstrap_ci, cluster_bootstrap_ci

    rng = np.random.default_rng(0)
    ranks = rng.integers(1, 60, size=60)
    values = (ranks <= 1).astype(float)
    clusters = np.repeat(np.arange(12), 5)

    item_mean, _, _ = bootstrap_ci(values, n=200, seed=42)
    cluster_mean, _, _ = cluster_bootstrap_ci(values, clusters, n=200, seed=42)
    assert item_mean == pytest.approx(cluster_mean) == pytest.approx(values.mean())
